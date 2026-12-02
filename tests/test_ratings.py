from __future__ import annotations

import copy
import json
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

from snooker_ai.ratings.ai import import_report, leaderboard, scan_reports
from snooker_ai.ratings.math import chronological_elo, expected_score, fit_elo
from snooker_ai.ratings.pro import (
    enrich_portraits,
    fetch_event_results,
    normalized_name,
    parse_calendar,
    parse_results,
    parse_roster,
    professional_board,
    recover_official_results,
)
from snooker_ai.ratings.store import RatingStore

A, B, C, D = "a"*64, "b"*64, "c"*64, "d"*64


def paired_report(seed=10000, pairs=20, wins=25):
    rows = []
    for i in range(pairs*2):
        rows.append({"paired_seed": seed+i//2, "a_seat": i % 2, "complete": True,
                     "a_outcome": "win" if i < wins else "loss"})
    return {"frames": len(rows), "results": rows,
            "rating_protocol": {"schema": 1, "stage": "full", "planning_version": "test",
                                "candidates": 32, "unit": "frame"},
            "policy_identities": [{"id": A, "name": "PPO", "update_number": 600, "algorithm": "ppo"},
                                  {"id": B, "name": "Q", "update_number": 10, "algorithm": "candidate_double_q"}],
            "policy_a": "old-missing-a.pt", "policy_b": "old-missing-b.pt"}


def test_expected_score_and_symmetry():
    assert expected_score(1500, 1500) == .5
    assert expected_score(1700, 1500) == pytest.approx(.7597469)
    assert expected_score(1100, 1500)+expected_score(1500, 1100) == pytest.approx(1)


def test_anchored_fitting_and_connected_components():
    games = [{"a": A, "b": B, "score": float(i < 75), "cluster": i//2} for i in range(100)]
    games.append({"a": C, "b": D, "score": 1, "cluster": "disconnected"})
    result = fit_elo(games, B, bootstrap=16)
    assert result[B]["rating"] == 1500
    assert result[A]["rating"] > 1600
    assert result[C]["rating"] is None
    assert not result[C]["connected"]
    assert result[C]["games"] == 1
    assert result[A]["interval95"][0] < result[A]["rating"] < result[A]["interval95"][1]


def test_all_wins_do_not_produce_infinite_rating_or_zero_uncertainty():
    games = [{"a": A, "b": B, "score": 1, "cluster": i//2} for i in range(40)]
    result = fit_elo(games, B, bootstrap=16)[A]
    assert np.isfinite(result["rating"])
    assert result["interval95"][1] - result["interval95"][0] > 100
    assert result["seed_pairs"] == 20
    assert result["provisional"]


def test_more_paired_evidence_narrows_interval():
    def width(count):
        games = [{"a": A, "b": B, "score": float(i % 4 < 3), "cluster": i//2}
                 for i in range(count)]
        entry = fit_elo(games, B, bootstrap=16)[A]
        return np.diff(entry["interval95"])[0]
    assert width(400) < width(40)


def test_chronological_daily_batches_are_order_invariant_and_zero_sum():
    games = [{"id": "1", "a": A, "b": B, "score": 1, "date": "2024-07-01"},
             {"id": "2", "a": B, "b": C, "score": 1, "date": "2024-07-01"},
             {"id": "3", "a": A, "b": C, "score": 0, "date": "2024-07-02"}]
    ratings, history = chronological_elo(games)
    assert chronological_elo(games[::-1]) == (ratings, history)
    assert ratings[B] == 1500
    assert sum(ratings.values()) == pytest.approx(4500)
    assert history[A][0]["rating"] == 1512


def test_invalid_results_rejected():
    with pytest.raises(ValueError):
        fit_elo([{"a": A, "b": B, "score": float("nan"), "cluster": 1}], B)
    with pytest.raises(ValueError):
        chronological_elo([{"id": "1", "a": A, "b": A, "score": 1, "date": "2024-01-01"}])


def test_import_is_idempotent_and_uses_frozen_hash_not_live_path(tmp_path):
    store = RatingStore(tmp_path/"league.sqlite3")
    report = paired_report()
    first = import_report(store, report, "report.json")
    second = import_report(store, report, "a-renamed-copy.json")
    assert first["added"] and not second["added"]
    table = leaderboard(store, first["protocol_id"], bootstrap=8)
    assert len(table["players"]) == 2
    assert sum(p["games"] for p in table["players"]) == 80
    assert {p["id"] for p in table["players"]} == {A, B}


def test_overlapping_and_label_swapped_reports_do_not_double_count(tmp_path):
    store = RatingStore(tmp_path/"league.sqlite3")
    report = paired_report(wins=40)
    one = import_report(store, report, "1.json")
    overlap = paired_report(seed=10010, pairs=20, wins=40)
    import_report(store, overlap, "2.json")
    swapped = copy.deepcopy(report)
    swapped["policy_identities"].reverse()
    for row in swapped["results"]:
        row["a_seat"] = 1-row["a_seat"]
        row["a_outcome"] = "loss"
    import_report(store, swapped, "3.json")
    table = leaderboard(store, one["protocol_id"], bootstrap=8)
    assert {p["games"] for p in table["players"]} == {60}


def test_conflicting_duplicate_is_withheld_without_harming_existing_results(tmp_path):
    store = RatingStore(tmp_path/"league.sqlite3")
    first = import_report(store, paired_report(wins=40), "1.json")
    result = import_report(store, paired_report(wins=0), "2.json")
    assert not result["valid"]
    assert result["invalid_reason"] == "conflicting_duplicate_result"
    table = leaderboard(store, first["protocol_id"], bootstrap=8)
    assert table["invalid_reports"] == 1
    assert {p["games"] for p in table["players"]} == {40}


def test_protocol_changes_never_mix_in_one_rating_pool(tmp_path):
    store = RatingStore(tmp_path/"league.sqlite3")
    one = paired_report()
    two = copy.deepcopy(one)
    two["rating_protocol"]["candidates"] = 64
    a = import_report(store, one, "1.json")
    b = import_report(store, two, "2.json")
    assert a["protocol_id"] != b["protocol_id"]
    assert len(leaderboard(store, bootstrap=8)["protocols"]) == 2
    assert {p["games"] for p in leaderboard(store, a["protocol_id"], bootstrap=8)["players"]} == {40}


@pytest.mark.parametrize("mutation", ["bad_seat", "bad_seed", "duplicate_seed", "bad_outcome"])
def test_invalid_pair_structure_fails_closed(tmp_path, mutation):
    report = paired_report()
    if mutation == "bad_seat":
        report["results"][1]["a_seat"] = 0
    if mutation == "bad_seed":
        report["results"][1]["paired_seed"] += 1
    if mutation == "duplicate_seed":
        report["results"][2]["paired_seed"] = report["results"][3]["paired_seed"] = 10000
    if mutation == "bad_outcome":
        report["results"][0]["a_outcome"] = "incomplete"
    with pytest.raises(ValueError):
        import_report(RatingStore(tmp_path/"league.sqlite3"), report, "broken.json")


def test_incomplete_pairs_are_not_scored_as_draws(tmp_path):
    report = paired_report()
    report["results"][0].update(complete=False, a_outcome="incomplete")
    result = import_report(RatingStore(tmp_path/"league.sqlite3"), report, "a.json")
    assert result["valid"] and result["accepted_frames"] == 38
    assert result["excluded_frames"] == 2
    for index in (2,4):
        report["results"][index].update(complete=False, a_outcome="incomplete")
    result = import_report(RatingStore(tmp_path/"other.sqlite3"), report, "a.json")
    assert not result["valid"] and result["accepted_frames"] == 0


def test_historical_report_requires_archival_identity_not_replaced_best(tmp_path):
    report = paired_report()
    report.pop("policy_identities")
    report.pop("rating_protocol")
    folder = tmp_path/"run/evaluations/update_000610"
    folder.mkdir(parents=True)
    source = folder/"report.json"
    store = RatingStore(tmp_path/"league.sqlite3")
    with pytest.raises(ValueError, match="SHA256"):
        import_report(store, report, source)
    (folder.parent.parent/"best_history.jsonl").write_text(json.dumps({
        "evaluation": "/old/run/evaluations/update_000610/report.json",
        "candidate_identity": {"sha256": A,"update":610},
        "incumbent_identity": {"sha256": B,"update":600}}))
    result = import_report(store, report, source)
    assert result["valid"]
    assert leaderboard(store, result["protocol_id"], bootstrap=8)["protocol"]["legacy_unverified"]


def test_scan_skips_unchanged_reports(tmp_path):
    folder = tmp_path/"runs/run/evaluations/update_000610"
    folder.mkdir(parents=True)
    (folder/"report.json").write_text(json.dumps(paired_report()))
    store = RatingStore(tmp_path/"league.sqlite3")
    assert scan_reports(store,tmp_path/"runs")["added"] == 1
    assert scan_reports(store,tmp_path/"runs")["added"] == 0


def result_html(*, scores=(4,2), stamp="2024-07-21 13:28:00Z", event=1847, walkover=False):
    score_html = '<td class="score">w/o</td>' if walkover else (
        f'<td class="first-score">{scores[0]}</td><td class="last-score">{scores[1]}</td>')
    return f'''<body id="latest"><table class="nav"><tr><td>ignore</td></tr></table>
    <table id="latest"><tr class="gradeA oneonone round15"><td class="time"><span data-localtime-format="HH:mm">{stamp}</span></td>
    <td class="round"><a href="?event={event}#r15">Final</a></td>
    <td class="player"><a href="?player=12" title="Judd Trump">Judd Trump</a></td>
    {score_html}<td class="player"><a href="?player=97" title="Shaun Murphy">Shaun Murphy</a></td></tr></table></body>'''


EVENT = {"id":"1847","name":"Shanghai Masters","season":2024,"url":"https://www.snooker.org/res/index.asp?template=22&event=1847"}


def test_public_result_dates_draws_and_walkovers():
    matches, summary = parse_results(result_html(), EVENT, as_of=date(2024,7,21))
    assert len(matches) == 1 and matches[0]["date"] == "2024-07-21"
    assert matches[0]["date_precision"] == "source_registration"
    assert summary["matches"] == 1
    draw, _ = parse_results(result_html(scores=(2,2)), EVENT, as_of=date(2024,7,21))
    assert draw[0]["score"] == .5
    zero, _ = parse_results(result_html(scores=(0,0)), EVENT, as_of=date(2024,7,21))
    assert not zero
    wo, meta = parse_results(result_html(walkover=True), EVENT, as_of=date(2024,7,21))
    assert not wo and meta["skipped"]["walkover_or_unplayed"] == 1
    assert not meta["issues"]


def test_future_and_unknown_dates_are_never_guessed():
    assert not parse_results(result_html(), EVENT, as_of=date(2024,7,20))[0]
    matches, summary = parse_results(result_html(stamp="unknown"), EVENT, as_of=date(2024,7,21))
    assert not matches and summary["issues"][0]["reason"] == "unknown_registration_date"


def test_source_event_id_survives_parent_child_duplicates_and_score_correction():
    first = parse_results(result_html(event=1950), EVENT, as_of=date(2024,7,21))[0][0]
    child = parse_results(result_html(event=1950,scores=(4,1)), {**EVENT,"id":"1950"}, as_of=date(2024,7,21))[0][0]
    assert first["id"] == child["id"]


def test_truncation_is_recovered_and_counts_verified():
    raw = result_html(event=1950)
    child_raw = result_html(event=1951).replace('player=97','player=98')
    draw = '<a href="?template=22&event=1847">Results</a> (2)<a href="?template=22&event=1950">Results</a> (1)<a href="?template=22&event=1951">Results</a> (1)'
    def get(url,**_):
        if "template=22" not in url:
            return draw
        if "event=1951" in url:
            return child_raw
        return raw
    matches, summary = fetch_event_results(SimpleNamespace(get=get), EVENT, as_of=date(2024,7,21),ttl=0)
    assert len(matches) == 2
    assert summary["complete_count_verified"] and summary["source_rows"] == 2
    assert len(summary["pages"]) == 2  # The already-covered child is not fetched twice.


def test_unrecoverable_truncation_fails_closed():
    def get(url,**_):
        return result_html() if "template=22" in url else '<a href="?template=22&event=1847">Results</a> (253)'
    with pytest.raises(ValueError,match="覆盖不完整"):
        fetch_event_results(SimpleNamespace(get=get), EVENT, as_of=date(2024,7,21),ttl=0)


@pytest.mark.parametrize("order", [("#","Start","End","Date","Name","Tour","Type"),
                                   ("Tour","#","Start","End","Date","Name","Type")])
def test_calendar_header_order_changes_are_supported(order):
    values={"#":"1","Start":"2024.07.15","End":"2024.07.21","Date":"15-21 Jul",
            "Name":'<a href="?event=1847">Shanghai Masters</a>',"Tour":"Main","Type":"Invitational"}
    html='<body id="diary"><table><tr><td>nav</td></tr></table><table id="diary"><tr>'+''.join(f'<th>{h}</th>' for h in order)+'</tr><tr class="gradeA">'+''.join(f'<td>{values[h]}</td>' for h in order)+'</tr></table></body>'
    events=parse_calendar(html,2024,"calendar")
    assert events[0]["id"] == "1847" and events[0]["start"] == "2024-07-15"


def test_empty_roster_error_page_cannot_overwrite_data():
    with pytest.raises(ValueError):
        parse_roster('<html>Foul and a Miss</html>',2024,"source")


@pytest.mark.parametrize("one,two", [("Mark Williams","Mark J Williams"),("Mohamed Shehab","Mohammed Shehab"),
    ("Kok Leong Lim","Lim Kok Leong"),("Florian Nuessle","Florian Nüßle"),("Ka Wai Cheung","Cheung Ka Wai")])
def test_source_aliases_are_one_person(one,two):
    assert normalized_name(one) == normalized_name(two)


def test_portraits_require_unique_normalized_identity_and_safe_media():
    players={A:{"id":A,"name":"Mark J Williams"},B:{"id":B,"name":"Unknown"}}
    payload={"data":[{"id":"wst-1","attributes":{"firstName":"Mark","surname":"Williams",
        "playerSlug":"mark-williams","media":{"profile":"photo.png"}}}]}
    enriched=enrich_portraits(players,payload)
    assert enriched[A]["photo"].endswith('/photo.png')
    assert "photo" not in enriched[B]
    payload["data"][0]["attributes"]["media"]["profile"]="https://bad.invalid/photo.png"
    enriched=enrich_portraits({A:{"id":A,"name":"Mark Williams"}},payload)
    assert "photo" not in enriched[A]


def test_pro_roster_keeps_unplayed_and_hides_amateurs_but_rates_them(tmp_path):
    store=RatingStore(tmp_path/"league.sqlite3")
    with store.connect() as db:
        for key,seasons in ((A,[2024]),(B,[2024]),(C,[])):
            db.execute("INSERT INTO pro_players VALUES (?,?)",(key,json.dumps({"id":key,"name":key[:1],"seasons":seasons})))
        game={"id":"match1","a":A,"b":C,"score":1,"date":"2024-07-21","season":2024,
              "frame_scores":[4,0],"a_name":"a","b_name":"c","event":"Event","round":"Final","source":"source"}
        db.execute("INSERT INTO pro_matches VALUES (?,?,?,?)",("match1",2024,game["date"],json.dumps(game)))
    board=professional_board(store)
    assert {p["id"] for p in board["players"]} == {A,B}
    assert board["players"][0]["rating"] == 1512
    assert board["players"][1]["rating"] == 1500 and board["players"][1]["rank"] is None


def test_server_rejects_invalid_settings_and_does_not_require_physics(tmp_path):
    from snooker_ai.ratings.server import Dashboard
    with pytest.raises(ValueError):
        Dashboard(RatingStore(tmp_path/"league.sqlite3"),tmp_path,interval=0)
    controller=Dashboard(RatingStore(tmp_path/"league.sqlite3"),tmp_path,auto=False)
    assert controller.status()["settings"]["auto"] is False
    assert controller.ai_board()["players"] == []


def test_frozen_evaluation_does_not_follow_a_replaced_latest_checkpoint(tmp_path):
    import torch

    from snooker_ai.ratings.ai import freeze_policy

    source = tmp_path/"latest.pt"
    torch.save({"update":600,"algorithm":"ppo"},source)
    frozen,identity = freeze_policy(source,tmp_path/"archive")
    torch.save({"update":700,"algorithm":"ppo"},source)
    assert torch.load(frozen,weights_only=True)["update"] == 600
    assert identity["update_number"] == 600
    assert freeze_policy(source,tmp_path/"archive")[1]["id"] != identity["id"]


def official_fixture():
    row=result_html(scores=(4,0)).split('<table id="latest">')[1].split('</table>')[0]
    row=row.replace('</tr>','<td><a class="scores" href="https://www.wst.tv/match-centre/played-uuid">details</a></td></tr>')
    wo=result_html(walkover=True).split('<table id="latest">')[1].split('</table>')[0]
    wo=wo.replace('player=97','player=98').replace('</tr>','<td><a class="scores" href="https://www.wst.tv/match-centre/wo-uuid">details</a></td></tr>')
    draw='<a href="?template=22&event=1847">Results</a> (2)<table id="event">'+row+wo+'</table>'
    attributes={"status":"Completed","homePlayer":{"firstName":"Judd","surname":"Trump"},
                "awayPlayer":{"firstName":"Shaun","surname":"Murphy"},
                "homePlayerScore":4,"awayPlayerScore":0,"startDateTime":"2024-07-21 13:00:00",
                "round":"Final","tournament":{"season":2024}}
    return draw,attributes


def test_official_completed_walkover_is_excluded_by_independent_draw():
    draw,attributes=official_fixture()
    fetched=[]
    def get(url,**_):
        fetched.append(url)
        return json.dumps({"data":{"attributes":attributes}})
    matches,summary=recover_official_results(SimpleNamespace(get=get),EVENT,[],{},draw,
                                              as_of=date(2024,7,21),ttl=0)
    assert len(matches)==1 and matches[0]["date_precision"]=="official_scheduled_start"
    assert summary["source_rows"]==2 and summary["skipped"]["walkover_or_unplayed"]==1
    assert not any('wo-uuid' in url for url in fetched)


@pytest.mark.parametrize('change', ['live','wrong_score','wrong_season'])
def test_official_recovery_requires_completed_status_and_cross_source_agreement(change):
    draw,attributes=official_fixture()
    if change=='live':
        attributes['status']='In Progress'
    elif change=='wrong_score':
        attributes['homePlayerScore']=3
    else:
        attributes['tournament']['season']=1982
    client=SimpleNamespace(get=lambda *_,**__: json.dumps({"data":{"attributes":attributes}}))
    with pytest.raises(ValueError):
        recover_official_results(client,EVENT,[],{},draw,as_of=date(2024,7,21),ttl=0)


def test_snapshot_watch_only_processes_new_due_updates_and_resumes(tmp_path,monkeypatch):
    import torch

    import snooker_ai.ratings.__main__ as cli

    snapshots=tmp_path/'snapshots'
    snapshots.mkdir()
    for update in (600,610,650,700):
        torch.save({'update':update,'algorithm':'ppo'},snapshots/f'update_{update:06d}.pt')
    store=RatingStore(tmp_path/'league.sqlite3')
    args=cli.parser().parse_args(['watch-ai','--snapshots',str(snapshots),
        '--opponents','heuristic','--once','--every','50','--after-update','600',
        '--out',str(tmp_path/'evaluations')])
    calls=[]
    monkeypatch.setattr(cli,'evaluate_league',lambda args,store:calls.append(args.candidate))
    assert cli.watch_league(args,store)['processed_snapshots']==2
    assert len(calls)==2
    assert cli.watch_league(args,store)['processed_snapshots']==2 and len(calls)==2
    torch.save({'update':750,'algorithm':'ppo'},snapshots/'update_000750.pt')
    assert cli.watch_league(args,store)['processed_snapshots']==3 and len(calls)==3


def test_robots_unavailable_does_not_bypass_endpoint_access_control(tmp_path,monkeypatch):
    import urllib.error

    from snooker_ai.ratings.http import CachedHTTP

    client=CachedHTTP(tmp_path/'cache',RatingStore(tmp_path/'league.sqlite3'),delay=0)
    calls=[]
    def request(url,headers=None):
        calls.append(url)
        raise urllib.error.HTTPError(url,403,'Forbidden',{},None)
    monkeypatch.setattr(client,'_request',request)
    with pytest.raises(urllib.error.HTTPError):
        client.get('https://matches.snooker.web.gc.wstservices.co.uk/v2/public-id')
    assert len(calls)==2  # Unavailable robots, then one public endpoint attempt; no bypass/retry.
