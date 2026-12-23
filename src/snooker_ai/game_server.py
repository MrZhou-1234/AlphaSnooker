"""Local, offline 3D game. Physics runs in a separate process from HTTP and rendering."""

from __future__ import annotations

import argparse
import json
import mimetypes
import multiprocessing as mp
import sys
import threading
import time
import traceback
import webbrowser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse
from uuid import uuid4

from .annotations import (
    FAILURE_NOTE_TAGS,
    LABEL_FIELDS,
    MANUAL_RESULT_KINDS,
    NOTE_TAGS,
    annotation_files,
    annotation_group,
    export_rated_annotations,
    imported_rows,
    imported_trial,
    ordered_annotations,
    position_key,
    restore_supplements,
    save_annotation,
)
from .game_controls import aim_target
from .game_jobs import annotation_paths_job, execute_job, ignore_worker_interrupt, preview_job
from .game_logic import LAYOUTS, MODES, GameSession
from .game_models import import_model, resolve_model_path
from .game_planning import (
    PlanningSettings,
    PlanningWorker,
    load_settings,
    save_settings,
    warm_physics_job,
)
from .game_shot_quality import recommendation_rank
from .game_table_mesh import pocket_surfaces
from .landing_region import checked_region
from .model import SearchConfig, State, TableConfig, load_config
from .shot_quality import corner_entry
from .progressive_planner import shot_key
from .rules import resolve_decision
from .strategy import score_context
from .table_geometry import render_geometry


class GameController:
    def __init__(self, config=None, mode="human_ai", layout="breakoff", seed=42,
                 checkpoint=None, device="cpu", *, settings_path=None, annotations_path=None,
                 shot_proposal_checkpoint=None):
        self.table, self.physics, self.uncertainty, configured_search = load_config(config)
        self.default_table = self.table
        self.geometry = render_geometry(self.table)
        self.geometry["surfaces"] = pocket_surfaces(self.table, self.geometry)
        self.search = configured_search if config else replace(SearchConfig.quick(), simple_attack_priority=True)
        if shot_proposal_checkpoint is not None:
            self.search = replace(self.search, shot_proposal_checkpoint=shot_proposal_checkpoint)
        if self.search.shot_proposal_checkpoint and self.search.shot_proposal_budget:
            from .shot_proposals import load_shot_proposer

            load_shot_proposer(self.search.shot_proposal_checkpoint)
        self.session = GameSession(
            mode, layout, self.table, self.physics, fixed_match_layout=self.search.fixed_match_layout
        )
        self.seed, self.checkpoint, self.device = seed, None, device
        self.model_info = None
        self.ai_checkpoints = [None, None]
        self.ai_model_infos = [None, None]
        self.executor = ProcessPoolExecutor(
            max_workers=1, mp_context=mp.get_context("spawn"), initializer=ignore_worker_interrupt
        )
        self.planner_worker = PlanningWorker()
        self.future = None
        self.job_kind = self.job_revision = None
        self.error = None
        self.recommendations = []
        self.selected_recommendation = self.preferred_recommendation = None
        self.last_record = None
        self.annotations_path = Path(annotations_path) if annotations_path else Path.cwd()/"datasets"/"manual_shots"
        self.annotation_count = len(annotation_files(self.annotations_path))
        self.annotation_trials = {}
        self.annotation_imported = {}
        self.annotation_positions = {}
        self.annotation_selection = None
        self.annotation_view = None
        self.pending_annotation_region = None
        self.lock = threading.RLock()
        self.status_serial = 0
        self.server_instance = uuid4().hex
        self.settings_path = Path(settings_path) if settings_path else Path.cwd()/"work"/"game_planning_settings.json"
        self.planning_settings = load_settings(self.settings_path)
        self.planning_job = self.planning_revision = None
        self.pending_auto_recovery = None
        self.planning = {"running": False, "phase": "idle", "message": "", "elapsed_seconds": 0.0}
        if checkpoint:
            try:
                self.apply_model(checkpoint)
                self.ai_checkpoints = [self.checkpoint, self.checkpoint]
                self.ai_model_infos = [dict(self.model_info), dict(self.model_info)]
            except (Exception, KeyboardInterrupt):
                self.close()
                raise

    def warmup(self):
        self.planner_worker.ensure_started()
        self.executor.submit(warm_physics_job)

    def active_model(self):
        if self.session.mode == "ai_ai":
            player = self.session.state.player
            return self.ai_checkpoints[player], self.ai_model_infos[player]
        return self.checkpoint, self.model_info

    def model_slots(self):
        return [dict(player=player, checkpoint=self.ai_checkpoints[player],
                     model_info=self.ai_model_infos[player]) for player in (0, 1)]

    def remember_model(self, identity):
        def matches(path, info):
            return (info is not None and path == identity.get("path")
                    and info["sha256"] == identity["sha256"])
        if matches(self.checkpoint, self.model_info):
            self.model_info = dict(identity)
        for player in (0, 1):
            if matches(self.ai_checkpoints[player], self.ai_model_infos[player]):
                self.ai_model_infos[player] = dict(identity)

    def preload_active_model(self):
        checkpoint, _ = self.active_model()
        if checkpoint:
            self.planner_worker.preload_model(checkpoint, self.device)

    def reset_planning_state(self):
        """A new turn must not inherit the previous turn's exhausted search."""
        self.pending_auto_recovery = None
        self.planning_job = self.planning_revision = None
        self.recommendations = []
        self.selected_recommendation = self.preferred_recommendation = None
        self.planning = {"running": False, "phase": "idle", "message": "", "elapsed_seconds": 0.0}

    def apply_model(self, path, player=None):
        if player is not None and (type(player) is not int or player not in (0, 1)):
            raise ValueError("模型所属玩家必须为 0（AI 01）或 1（AI 02）")
        selected = resolve_model_path(path)
        identity = self.planner_worker.load_model(selected, self.device) if selected else None
        # Publish only after the inference worker has successfully loaded it.
        if player is None:
            self.checkpoint, self.model_info = selected, identity
        else:
            self.ai_checkpoints[player], self.ai_model_infos[player] = selected, identity
        self.session.invalidate()
        self.reset_planning_state()

    def close(self):
        try:
            self.planner_worker.close()
        finally:
            self.executor.shutdown(wait=True, cancel_futures=True)

    def stop_planning(self, *, clear=False, message="已停止补充，已有方案仍可选择出杆"):
        self.pending_auto_recovery = None
        self.planner_worker.cancel()
        self.planning_job = None
        if self.planning.get("running"):
            self.planning["elapsed_seconds"] = time.monotonic()-self.planning["started"]
            self.planning.update(running=False, phase="stopped", message=message)
        if clear:
            self.recommendations = []
            self.selected_recommendation = self.preferred_recommendation = None

    def _select(self, index):
        self.session.accept_preview(self.session.revision, self.recommendations[index])
        self.selected_recommendation = index
        self.adopt_placement(self.recommendations[index])

    def _append_option(self, plan):
        if not plan.get("executable_recommendation", True) or plan.get("nominal", {}).get("foul_points"):
            return
        if not plan.get("nominal", {}).get("trajectories"):
            return
        plan["model_player"] = self.session.state.player
        key = shot_key(plan["shot"])
        index = next((i for i, old in enumerate(self.recommendations) if shot_key(old["shot"]) == key), None)
        if index is None:
            if self.session.layout_mode and len(self.recommendations) >= 12:
                replaceable = (i for i in range(len(self.recommendations))
                               if i not in (self.selected_recommendation, self.preferred_recommendation))
                index = min(replaceable, key=lambda i: recommendation_rank(self.recommendations[i]))
                if recommendation_rank(plan) <= recommendation_rank(self.recommendations[index]):
                    return
                self.recommendations[index] = plan
            else:
                index = len(self.recommendations)
                self.recommendations.append(plan)
        else:
            previous = self.recommendations[index]
            if (previous.get("robustness", {}).get("samples", 0)
                    > plan.get("robustness", {}).get("samples", 0)):
                return
            # Only confidence/analysis may refine an existing option. Even an
            # intent-label change must not silently alter a selected stroke.
            plan["shot"] = previous["shot"]
            if plan.get("model_usage"):
                plan["model_usage"]["selected_is_actor_first"] = (
                    plan["shot"] == plan["model_usage"].get("actor_first_shot"))
            self.recommendations[index] = plan
        if self.selected_recommendation is None or self.selected_recommendation == index:
            self._select(index)
        eligible = [i for i, option in enumerate(self.recommendations)
                    if option.get("automatic_eligible", True)]
        entries = {}
        for i in eligible:
            option = self.recommendations[i]
            selected = option.get("tactical_decision", {}).get("selected", {})
            entry = corner_entry(option["shot"].get("target_id"), selected.get("nominal_route", {}))
            if entry and option.get("nominal", {}).get("points"):
                entries[i] = entry
        direct = {key for key, assisted in entries.values() if not assisted}
        eligible = [i for i in eligible if i not in entries or not entries[i][1] or entries[i][0] not in direct]
        from .safety import DEFENSIVE_STROKES

        defense = {
            i: self.recommendations[i].get("tactical_decision", {}).get("selected", {}).get("defense", {})
            for i in eligible
            if self.recommendations[i]["shot"].get("intent") in DEFENSIVE_STROKES
        }
        if any(row.get("defense_grade") in ("high_quality", "containing") for row in defense.values()):
            eligible = [i for i in eligible if defense.get(i, {}).get("defense_grade") != "attack_left"]
        elif any(row.get("opponent_easy_direct_pot") is False for row in defense.values()):
            eligible = [i for i in eligible if defense.get(i, {}).get("opponent_easy_direct_pot") is not True]
        self.preferred_recommendation = max(eligible, key=lambda i: recommendation_rank(self.recommendations[i])) \
            if eligible else None
        identity = plan.get("policy_identity")
        if identity:
            self.remember_model(identity)

    def collect(self):
        for message in self.planner_worker.poll():
            if message["kind"] == "warmup_error":
                self.pending_auto_recovery = None
                self.error = "物理引擎预热失败："+message["error"]
                self.planning.update(running=False, phase="error", message=self.error)
                continue
            if message["kind"] == "loaded":
                self.remember_model(message["model"])
                continue
            if message.get("id") != self.planning_job or self.planning_revision != self.session.revision:
                continue
            kind = message["kind"]
            if kind == "progress":
                self.planning.update({key: message[key] for key in ("phase", "message", "examined", "failures")})
            elif kind == "option":
                self._append_option(message["plan"])
                if self.recommendations and self.planning.get("first_option_seconds") is None:
                    self.planning["first_option_seconds"] = message["elapsed"]
            elif kind in ("done", "error"):
                self.planning.update(running=False, elapsed_seconds=time.monotonic()-self.planning["started"])
                if kind == "error":
                    self.planning.update(phase="error", message="部分搜索未完成，保留已有方案："+message["error"])
                    if not self.recommendations:
                        self.error = message["error"]
                else:
                    reason = message.get("reason", "completed")
                    capped = reason == "physics_call_budget" or reason.startswith("physics_stage_budget:")
                    limited = reason == "deadline" or capped
                    summary = "已达物理仿真次数上限" if capped else ("已到思考时限" if limited else "本轮搜索完成")
                    hint = "，未找到合法方案，可提高仿真次数上限后重试" if capped else "，未找到合法方案，可增加时限后重试"
                    self.planning.update(phase="deadline" if limited else "completed",
                        stop_reason=reason, telemetry=message.get("planning_telemetry", {}),
                        message=summary + ("，可选择已有方案出杆" if self.recommendations else hint))
                self.planning_job = None
                if (kind == "done" and self.preferred_recommendation is None
                        and self.planning.get("automatic") and not self.planning.get("attempt")):
                    # Never charge process/JIT warmup to a retry's shot budget.
                    self.planner_worker.ensure_started()
                    self.pending_auto_recovery = (self.session.revision, time.monotonic()+60)
                    self.planning.update(running=True, phase="recovery_warmup",
                        message="首轮未找到可靠方案，正在准备一次补充解球搜索")
        if self.pending_auto_recovery:
            revision, deadline = self.pending_auto_recovery
            if revision != self.session.revision or time.monotonic() >= deadline:
                self.pending_auto_recovery = None
                self.planning.update(running=False, phase="error", message="补搜未能启动，请重新推荐或检查物理引擎")
            elif self.planner_worker.ready:
                self.pending_auto_recovery = None
                self.start_planning(automatic=True, attempt=1)
        if self.future is None or not self.future.done():
            return
        future, kind, revision = self.future, self.job_kind, self.job_revision
        self.future = None
        try:
            result = future.result()
            if revision != self.session.revision:
                return
            if kind == "preview":
                self.recommendations = result.pop("recommendations", [])
                self.selected_recommendation = 0 if self.recommendations else None
                self.session.accept_preview(revision, result)
                self.adopt_placement(result)
            elif kind == "annotation":
                before = self.session.state.to_dict()
                group = self._supplement_group(before)
                if group is not None:
                    result["supplement_for"] = dict(frame_id=group[0], position=group[1])
                record = dict(number=len(self.annotation_trials) + 1,
                    frame_number=self.session.frame_number, before=before,
                    ideal=self.session.preview, actual=result, annotation_id=uuid4().hex,
                    annotation_time=datetime.now(timezone.utc).isoformat(),
                    initial_region=self.pending_annotation_region, label=None)
                next_state = State.from_dict(result["next_state"])
                self.annotation_trials[record["annotation_id"]] = record
                self._show_annotation_position(record, "after", next_state, autoplay=True)
            elif kind == "annotation_paths":
                record = self.annotation_imported[self.annotation_selection]
                # Cache the most recently replayed compact stroke only.
                outcome = {**record["imported_row"]["outcome"], **result}
                self.last_record["ideal"] = {**record["ideal"], "nominal": outcome}
                self.last_record["actual"] = {**record["actual"], "outcome": outcome}
            else:
                self.last_record = self.session.finish_stroke(result)
                self.reset_planning_state()
                self.preload_active_model()
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            if not isinstance(error, ValueError):
                traceback.print_exc()
        finally:
            if kind == "annotation":
                self.pending_annotation_region = None

    def _use_table(self, table):
        if table == self.table:
            return
        geometry = render_geometry(table)
        geometry["surfaces"] = pocket_surfaces(table, geometry)
        self.table = self.session.table = table
        self.geometry = geometry

    def _show_annotation_position(self, record, view, state, *, autoplay=False):
        self.stop_planning(clear=True)
        self.reset_planning_state()
        # A supplement must use the same pocket geometry as its source candidates.
        self._use_table(TableConfig(**record["actual"]["table"]))
        self.session.state = state
        self.session.placement_locked = view == "before" or not state.cue_in_hand
        self.session.invalidate()
        self.annotation_selection, self.annotation_view = record["annotation_id"], view
        self.last_record = {key: record[key] for key in ("number", "frame_number", "before", "ideal", "actual", "annotation_id")}
        self.last_record["annotation_autoplay"] = autoplay

    def _active_annotation(self, identity):
        return self.annotation_imported.get(identity) or self.annotation_trials.get(identity)

    def _supplement_group(self, before):
        if not self.annotation_positions:
            return None
        key = position_key(before)
        selected = self._active_annotation(self.annotation_selection)
        if selected and self.annotation_view == "before":
            group = annotation_group(selected["actual"])
            if self.annotation_positions.get(group) == key:
                return group
        # Continuing from a main-line result may match the NEXT position.
        matches = [group for group, state in self.annotation_positions.items() if state == key]
        return matches[0] if len(matches) == 1 else None

    def annotation_import(self, text):
        self.collect()
        if self.future is not None or not self.session.layout_mode:
            raise ValueError("请在自由摆球模式等待当前操作完成后导入")
        rows = imported_rows(text, self.default_table, self.annotations_path)
        self.annotation_positions = restore_supplements(rows, self.annotations_path)
        self.annotation_imported = {identity: imported_trial(row, index)
                                    for index, (identity, row) in enumerate(rows.items(), 1)}
        record = next((r for r in self.annotation_imported.values() if r["label"]["rating"] is None),
                      next(iter(self.annotation_imported.values())))
        self.error = None
        self._show_annotation_position(record, "before", State.from_dict(record["before"]))
        return self.status()

    def annotation_export(self, *, rated_only=False):
        if rated_only:
            return export_rated_annotations(self.annotations_path)
        rows = [record["imported_row"] for record in self.annotation_imported.values()]
        rows.extend(record["saved_row"] for identity, record in self.annotation_trials.items()
                    if identity not in self.annotation_imported and "saved_row" in record
                    and annotation_group(record["saved_row"]) in self.annotation_positions)
        return "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            for row in ordered_annotations(rows)
        ).encode("utf-8")

    def _annotation_status(self):
        history = [dict(id=identity, number=record["number"], scores=record["before"]["scores"],
                        player=record["before"]["player"], points=record["actual"]["points"],
                        foul_points=record["actual"]["foul_points"],
                        rating=record["label"]["rating"] if record["label"] else None,
                        imported="imported_row" in record, candidate=record["actual"].get("candidate"),
                        supplement_for=record["actual"].get("supplement_for"),
                        created_at=record["annotation_time"])
                   for collection in (self.annotation_imported, self.annotation_trials)
                   for identity, record in collection.items() if collection is self.annotation_imported
                   or identity not in self.annotation_imported]
        history = list(ordered_annotations(history))
        counts = {}
        active_supplement = {}
        for row in history:
            del row["created_at"]
            if row["supplement_for"]:
                group = annotation_group(row)
                counts[group] = counts.get(group, 0) + 1
                row["supplement_index"] = counts[group]
                if row["id"] == self.annotation_selection:
                    active_supplement = dict(supplement_for=row["supplement_for"], supplement_index=counts[group])
        selected = self._active_annotation(self.annotation_selection)
        if not selected:
            return history, None
        result = selected["actual"]
        outcome = result["outcome"]
        details = dict(id=self.annotation_selection, number=selected["number"], view=self.annotation_view,
                       **active_supplement,
                       label=selected["label"], initial_region=selected["initial_region"],
                       points=result["points"], foul_points=result["foul_points"],
                       cue_stop=outcome["final_positions"].get("cue"),
                       candidate=result.get("candidate"), decision=result["executed_shot"].get("decision"),
                       cue_cushion_count=sum("cushion" in event["type"] and tuple(event.get("ids", ()))[:1] == ("cue",)
                                              for event in outcome["events"]))
        return history, details

    def adopt_placement(self, plan):
        xy = plan["shot"].get("cue_position")
        if self.session.state.cue_in_hand and xy:
            self.session.state = replace(self.session.state, balls=tuple(
                replace(b, x=xy[0], y=xy[1]) if b.id == "cue" else b for b in self.session.state.balls))
            self.session.placement_locked = True

    def status(self):
        self.collect()
        self.status_serial += 1
        state = self.session.state
        checkpoint, model_info = self.active_model()
        planning = dict(self.planning)
        if planning.get("running"):
            planning["elapsed_seconds"] = time.monotonic()-planning["started"]
        planning["options_found"] = len(self.recommendations)
        planning["warming_up"] = self.planner_worker.process is not None and not self.planner_worker.ready
        planning["first_target_missed"] = bool(planning.get("running")
            and planning.get("first_option_seconds") is None
            and planning["elapsed_seconds"] > planning.get("first_seconds", 3))
        annotation_history, annotation_selected = self._annotation_status() if self.session.layout_mode else ([], None)
        return dict(state=state.to_dict(), mode=self.session.mode, human_turn=self.session.human_turn,
            targets=self.session.targets, on_ids=state.on_ids, revision=self.session.revision,
            status_serial=self.status_serial, server_instance=self.server_instance,
            busy=self.future is not None,
            job=self.job_kind if self.future else None, planning=planning,
            planning_settings=self.planning_settings.to_dict(), preview=self.session.preview,
            planning_ready=self.planner_worker.ready,
            record=self.last_record, history_count=len(self.session.history),
            annotation_count=self.annotation_count, annotation_history=annotation_history,
            annotation_selected=annotation_selected,
            annotation_imported_count=len(self.annotation_imported),
            annotation_options={"note_tags": NOTE_TAGS, "failure_tags": list(FAILURE_NOTE_TAGS),
                                "manual_results": MANUAL_RESULT_KINDS}
            if self.session.layout_mode else None,
            annotation_saved=self.annotation_selection if annotation_selected and annotation_selected["label"]
            and annotation_selected["label"]["rating"] is not None else None,
            table=asdict(self.table), physics=asdict(self.physics), geometry=self.geometry,
            legacy_annotation_table=self.table != self.default_table,
            score_context=asdict(score_context(state)), checkpoint=checkpoint,
            match=self.session.match_status(), win_estimate=self.session.win_estimate(self.uncertainty),
            model_info=model_info, ai_models=self.model_slots(),
            layout_editor=self.session.layout_status(),
            single_model=dict(checkpoint=self.checkpoint, model_info=self.model_info),
            model_player=state.player if self.session.mode == "ai_ai" else None,
            directed_safety=self.search.directed_safety, error=self.error,
            placement={"required": state.cue_in_hand and self.session.human_turn and not state.pending_choices,
                       "locked": self.session.placement_locked, "area": state.hand_area},
            recommendations=[dict(index=i, shot=p["shot"], points=p["nominal"].get("points", 0),
                foul_points=p["nominal"].get("foul_points", 0),
                scoring_rate=p.get("robustness", {}).get("legal_scoring_rate"),
                stage_label=p.get("thinking", {}).get("label", "方案"),
                automatic_eligible=p.get("automatic_eligible", True),
                automatic_rejection_reasons=p.get("automatic_rejection_reasons", []),
                next_position=p.get("tactical_decision", {}).get("selected", {}).get("position"),
                defense=p.get("tactical_decision", {}).get("selected", {}).get("defense"),
                preferred=i == self.preferred_recommendation) for i, p in enumerate(self.recommendations)],
            selected_recommendation=self.selected_recommendation,
            preferred_recommendation=self.preferred_recommendation)

    def start_planning(self, *, automatic=False, attempt=0):
        self.session.require_plannable()
        unlimited = self.session.layout_mode
        if unlimited:
            automatic = False
        self.session.invalidate()
        self.recommendations = []
        self.selected_recommendation = self.preferred_recommendation = None
        started = time.monotonic()
        settings = self.planning_settings.to_dict()
        checkpoint, model_info = self.active_model()
        self.planning = dict(settings, started=started, running=True, phase="initial",
                             automatic=automatic, attempt=attempt,
                             unlimited=unlimited,
                             elapsed_seconds=0.0, first_option_seconds=None,
                             message="正在补充搜索接触、防守和一至两库解球" if attempt
                             else "先寻找可执行方案，找到后将在下方逐项显示")
        if unlimited:
            self.planning["total_seconds"] = None
        payload = dict(state=self.session.state.to_dict(), table=asdict(self.table), physics=asdict(self.physics),
            uncertainty=asdict(self.uncertainty), search=asdict(self.search), settings=settings,
            seed=self.seed+len(self.session.history)*2+attempt*3571, recovery=bool(attempt),
            checkpoint=checkpoint, device=self.device,
            checkpoint_sha256=model_info["sha256"] if model_info else None,
            started=started, deadline=None if unlimited else started+self.planning_settings.total_seconds)
        self.planning_revision = self.session.revision
        self.planning_job = self.planner_worker.start(payload)

    def command(self, action, data):
        self.collect()
        if self.future is not None:
            raise ValueError("正在计算上一杆，请等待完成")
        self.error = None
        if action == "annotate_save":
            record = self._active_annotation(self.annotation_selection)
            if not self.session.layout_mode or record is None:
                raise ValueError("请在自由摆球模式完成一次标注试杆")
            if "imported_row" in record and "desired_cue_m" not in data:
                data = {**data, "desired_cue_m": record["imported_row"].get("desired_cue_m")}
            saved = save_annotation(self.annotations_path, record, **data)
            record["label"] = {key: saved[key] for key in LABEL_FIELDS}
            if "imported_row" in record:
                record["imported_row"].update(record["label"])
            elif saved.get("supplement_for"):
                record["saved_row"] = saved
            self.annotation_count = len(annotation_files(self.annotations_path))
            return self.status()
        if action == "annotate_checkout":
            record = self._active_annotation(data.get("attempt_id"))
            view = data.get("view")
            if not self.session.layout_mode or record is None or view not in ("before", "after"):
                raise ValueError("请选择本次会话中有效的标注杆和球形")
            raw = record["before"] if view == "before" else record["actual"]["next_state"]
            replay_cached = (self.last_record if self.last_record
                             and self.last_record.get("annotation_id") == record["annotation_id"] else None)
            self._show_annotation_position(record, view, State.from_dict(raw))
            if replay_cached and replay_cached["actual"]["outcome"].get("trajectories"):
                self.last_record.update(ideal=replay_cached["ideal"], actual=replay_cached["actual"])
            actual = self.last_record["actual"]
            if ("imported_row" in record and data.get("prepare_replay") and not actual["executed_shot"].get("decision")
                    and not actual["outcome"].get("trajectories")):
                self.job_kind, self.job_revision = "annotation_paths", self.session.revision
                self.future = self.executor.submit(annotation_paths_job, record["before"],
                    actual["executed_shot"], actual["table"], actual["physics"])
            return self.status()
        if action == "annotate_continue":
            if not self.session.layout_mode:
                raise ValueError("请在自由摆球模式开始人工标注")
            self.annotation_selection = self.annotation_view = None
            self.last_record = None
            return self.status()
        if action == "annotate_try":
            if (not self.session.layout_mode or not self.session.preview
                    or self.session.preview.get("source") != "manual_stroke_nominal_physics_preview"):
                raise ValueError("请在自由摆球模式手动调整杆法并预演")
            self.pending_annotation_region, _ = checked_region(data.get("desired_cue_region"), self.table)
            self.stop_planning(message="标注试杆")
            self.job_kind, self.job_revision = "annotation", self.session.revision
            self.future = self.executor.submit(execute_job, self.session.state.to_dict(),
                asdict(self.session.action_to_execute()), asdict(self.table), asdict(self.physics),
                asdict(self.uncertainty), self.seed, False, classify_stroke=False)
            return self.status()
        if action == "planning_settings":
            settings = PlanningSettings(**data)
            save_settings(self.settings_path, settings)
            self.planning_settings = settings
            return self.status()
        if action == "stop_planning":
            self.stop_planning()
            return self.status()
        if action.startswith("layout_") or (action == "move" and self.session.layout_mode):
            if action == "layout_add":
                self.session.layout_add(data["colour"], data["xy"])
            elif action == "layout_remove":
                self.session.layout_remove(data["id"])
            elif action == "layout_context":
                self.session.layout_context(**data)
            elif action == "layout_reset":
                self._use_table(self.default_table)
                self.session.layout_reset(data["preset"])
            elif action == "layout_import":
                self._use_table(self.default_table)
                self.session.layout_import(data["state"])
            elif action == "move":
                self.session.move_ball(data["id"], data["xy"])
            else:
                raise ValueError("未知摆球操作")
            self.stop_planning(clear=True)
            self.reset_planning_state()
            self.last_record = None
            self.annotation_selection = self.annotation_view = None
            return self.status()
        if action not in ("recommendation", "fire"):
            self.stop_planning(clear=True)
        if action == "new":
            self._use_table(self.default_table)
            mode = data.get("mode", "human_ai")
            self.session = GameSession(mode, data.get("layout", "breakoff"), self.table, self.physics,
                                       first_breaker=data.get("first_breaker", self.session.first_breaker),
                                       best_of=data.get("best_of", self.session.best_of),
                                       fixed_match_layout=self.search.fixed_match_layout)
            self.session.state = replace(self.session.state, ruleset="standard" if self.session.layout_mode
                                         else data.get("ruleset", "standard"))
            self.last_record = None
            self.annotation_selection = self.annotation_view = None
            self.reset_planning_state()
            self.preload_active_model()
        elif action == "next_frame":
            self.session.next_frame()
            self.last_record = None
            self.reset_planning_state()
            self.preload_active_model()
        elif action == "place":
            self.session.place_cue(data.get("xy"), data.get("locked", True))
        elif action == "recommendation":
            index = int(data["index"])
            if not 0 <= index < len(self.recommendations):
                raise ValueError("推荐路线已失效，请重新请求 AI 推荐")
            if "shot" in data and shot_key(data["shot"]) != shot_key(self.recommendations[index]["shot"]):
                raise ValueError("该方案已更新，请从最新列表选择")
            self._select(index)
        elif action == "invalidate":
            self.session.invalidate()
        elif action == "move":
            self.session.move_ball(data["id"], data["xy"])
        elif action == "decision":
            self.session.state = resolve_decision(self.session.state, data["decision"], self.table, self.physics)
            self.session.settle_frame()
            self.session.invalidate()
            self.session.placement_locked = not self.session.state.cue_in_hand
            self.reset_planning_state()
        elif action == "model":
            player = data.get("player", self.session.state.player if self.session.mode == "ai_ai" else None)
            self.apply_model(data.get("path", ""), player)
        elif action == "search":
            enabled = data.get("directed_safety")
            if not isinstance(enabled, bool):
                raise ValueError("增强防守设置必须为布尔值")
            self.search = replace(self.search, directed_safety=enabled)
            self.session.invalidate()
            self.reset_planning_state()
        elif action == "preview":
            self.session.require_plannable()
            if self.session.state.phase == "finished":
                raise ValueError("本局已经结束")
            manual = data.get("shot")
            if self.session.state.pending_choices and (manual or self.session.human_turn and not self.session.layout_mode):
                raise ValueError("请先选择裁判决定")
            if manual and not self.session.human_turn:
                raise ValueError("当前为 AI 回合")
            if manual:
                if self.session.state.cue_in_hand and not self.session.placement_locked:
                    raise ValueError("请先在 D 区移动母球并单击锁定位置")
                manual = dict(manual)
                from .model import Shot

                manual["target_id"] = aim_target(self.session.state, Shot(**manual), self.physics,
                                                practice=self.session.mode == "practice")
                self.session.choose_practice_target(manual.get("target_id"))
                if self.session.state.cue_in_hand:
                    manual["cue_position"] = self.session.state.cue.xy.tolist()
                self.session.invalidate()
                self.job_kind, self.job_revision = "preview", self.session.revision
                checkpoint, model_info = self.active_model()
                self.future = self.executor.submit(preview_job, self.session.state.to_dict(),
                    asdict(self.table), asdict(self.physics), asdict(self.uncertainty),
                    self.seed+len(self.session.history)*2, manual, checkpoint, self.device,
                    asdict(self.search), True, model_info["sha256"] if model_info else None)
            else:
                self.start_planning(automatic=bool(data.get("automatic", False)))
        elif action == "fire":
            if data.get("automatic") and (self.session.preview is None
                    or not self.session.preview.get("automatic_eligible", True)):
                raise ValueError("当前路线尚未通过自动出杆检查，请等待风险复核或选择其他方案")
            shot = self.session.action_to_execute()
            self.annotation_selection = self.annotation_view = None
            self.stop_planning(message="已采用当前方案，停止后台补充")
            if shot.decision:
                self.session.state = resolve_decision(self.session.state, shot.decision, self.table, self.physics)
                self.session.settle_frame()
                self.session.invalidate()
                self.reset_planning_state()
            else:
                self.job_kind, self.job_revision = "execute", self.session.revision
                self.future = self.executor.submit(execute_job, self.session.state.to_dict(), asdict(shot),
                    asdict(self.table), asdict(self.physics), asdict(self.uncertainty),
                    self.seed+len(self.session.history)*2+1, bool(data.get("noise", True)))
            # If cancellation needed a hard stop, warm the next planning worker
            # during this stroke and its animation, rather than at the next click.
            self.planner_worker.ensure_started()
            self.preload_active_model()
        else:
            raise ValueError("Unknown command")
        return self.status()

    def wait_for_planning(self, timeout=60):
        until = time.monotonic()+timeout
        while time.monotonic() < until:
            self.collect()
            if not self.planning.get("running"):
                return self.status()
            time.sleep(.01)
        raise TimeoutError("Interactive planning did not finish")


def handler(controller):
    web_root = Path(__file__).with_name("web").resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, data, content_type="application/json; charset=utf-8", download=None):
            raw = (
                json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
                if isinstance(data, (dict, list))
                else data
            )
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                if download:
                    self.send_header("Content-Disposition", f'attachment; filename="{download}"')
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # Reload/closing a polling browser is an expected disconnect.
                return

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/annotations/working":
                with controller.lock:
                    content = controller.annotation_export()
                self.respond(200, content, "application/x-ndjson; charset=utf-8",
                             download="manual_shots_edited.jsonl")
                return
            if path == "/api/annotations":
                with controller.lock:
                    content = controller.annotation_export(rated_only=True)
                self.respond(200, content, "application/x-ndjson; charset=utf-8", download="manual_shots.jsonl")
                return
            if path in ("/api/status", "/api/save"):
                try:
                    with controller.lock:
                        result = (
                            controller.status()
                            if path.endswith("status")
                            else controller.session.to_dict()
                        )
                    self.respond(200, result)
                except Exception as error:
                    self.respond(503, {"error": f"{type(error).__name__}: {error}"})
                return
            target = (web_root / ("game.html" if path == "/" else path.lstrip("/"))).resolve()
            if not target.is_relative_to(web_root) or not target.is_file():
                self.respond(404, {"error": "Not found"})
                return
            mime = (
                "text/javascript"
                if target.suffix == ".js"
                else mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            )
            self.respond(200, target.read_bytes(), mime)

        def do_POST(self):
            # Same-origin writes; local file access stays on the game host.
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                self.respond(403, {"error": "Origin mismatch"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                path = urlparse(self.path).path
                if path == "/api/annotations/import":
                    if not 0 < length <= 128 * 1024 * 1024:
                        raise ValueError("请选择非空的 JSONL 文件，文件上限 128 MiB")
                    data = self.rfile.read(length).decode("utf-8-sig")
                    with controller.lock:
                        result = controller.annotation_import(data)
                    self.respond(200, result)
                    return
                if path == "/api/model-upload":
                    with controller.lock:
                        if controller.future is not None:
                            raise ValueError("正在计算上一杆，请等待完成")
                    path = import_model(
                        self.rfile,
                        length,
                        unquote(self.headers.get("X-Model-Filename", "")),
                        Path.cwd() / "runs" / "imported_models",
                    )
                    self.respond(200, {"path": path})
                    return
                if not 0 < length <= 65536:
                    raise ValueError("Invalid request length")
                data = json.loads(self.rfile.read(length))
                with controller.lock:
                    result = controller.command(
                        urlparse(self.path).path.removeprefix("/api/"), data
                    )
                self.respond(200, result)
            except (ValueError, KeyError, TypeError) as error:
                self.respond(400, {"error": str(error)})
            except Exception as error:
                self.respond(503, {"error": f"{type(error).__name__}: {error}"})

    return Handler


def serve(args):
    controller = None
    try:
        try:
            controller = GameController(
                args.config, args.mode, args.layout, args.seed, args.checkpoint, args.device,
                shot_proposal_checkpoint=getattr(args, "shot_proposal_checkpoint", None),
            )
        except (ImportError, RuntimeError) as error:
            raise SystemExit(
                f"无法启动游戏：物理环境检查失败。\nPython: {sys.executable}\n"
                f"{type(error).__name__}: {error}\n"
                "请使用项目的 start.cmd，或将 SNOOKER_PYTHON 设置为已安装 "
                "pooltool-billiards==0.6.0 的 Python 3.10–3.13 环境。"
            ) from None
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler(controller)) as server:
            controller.warmup()
            url = f"http://127.0.0.1:{server.server_port}"
            print(f"Snooker Studio: {url}\n远程使用时在 VS Code 转发此端口。Ctrl+C 退出。", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if controller is not None:
            controller.close()


def main():
    parser = argparse.ArgumentParser(description="离线三维斯诺克游戏")
    parser.add_argument("--mode", choices=MODES, default="human_ai")
    parser.add_argument("--layout", choices=LAYOUTS, default="breakoff")
    parser.add_argument("--config")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint")
    parser.add_argument("--shot-proposal-checkpoint", help="Separate learned shot proposal model (.pt)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    serve(parser.parse_args())


if __name__ == "__main__":
    mp.freeze_support()
    main()
