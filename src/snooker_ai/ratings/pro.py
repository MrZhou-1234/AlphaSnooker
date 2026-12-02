"""Public professional rosters/results, with replayable match-level Elo."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit

from .math import chronological_elo
from .store import utc_now

BASE = "https://www.snooker.org"
SEASONS = (2024, 2025, 2026)
WST_PLAYERS = "https://players.snooker.web.gc.wstservices.co.uk/v2?page.size=200"
OFFICIAL_ROSTERS = {
    2024: "https://www.wst.tv/news/2024/june/05/tour-players/",
    2025: "https://www.wst.tv/news/2025/june/09/2025-26-world-snooker-tour-players/",
    2026: "https://www.wst.tv/news/2026/june/04/2026-27-world-snooker-tour-players/",
}
ALIASES = {
    "markwilliams": "markjwilliams", "mohamedshehab": "mohammedshehab",
    "manasawinphetmalaikul": "mphetmalaikul", "thanawattirapongpaiboon": "ttirapongpaiboon",
    "kokleonglim": "limkokleong", "mahailong": "mahailong",
    "thorchuanleong": "rorythor", "floriannuessle": "floriannussle",
    "kawaicheung": "cheungkawai", "onyeeng": "ngonyee",
}


def soup_of(raw):
    try:
        from bs4 import BeautifulSoup
    except ImportError as error:
        raise RuntimeError("球员数据采集需要 beautifulsoup4，请安装项目的 .[ratings] 扩展") from error
    return BeautifulSoup(raw, "html.parser")


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def normalized_name(name):
    name = unicodedata.normalize("NFKD", name).casefold()
    key = "".join(c for c in name if c.isalnum() and not unicodedata.combining(c))
    return ALIASES.get(key, key)


def parse_official_names(raw):
    html = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    names = []
    pattern = r'''\bcontent:('(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")'''
    for match in re.finditer(pattern, html):
        try:
            text = ast.literal_eval(match[1])
        except (ValueError, SyntaxError):
            continue
        if "Trump" not in text or "Tour" not in text:
            continue
        lines = soup_of(text).get_text("\n", strip=True).splitlines()
        for i, line in enumerate(lines):
            line = clean(line)
            numbered = re.fullmatch(r"\d{1,3}\s+(.+)", line)
            if numbered:
                name = numbered[1]
            elif re.fullmatch(r"\d{1,3}", line) and i+1 < len(lines):
                name = clean(lines[i+1])
            else:
                continue
            name = re.sub(r"\s*\([^)]*\)", "", name).strip()
            if name and name not in ("TBC", "July"):
                names.append(name)
    names = list(dict.fromkeys(names))
    if len(names) < 100:
        raise ValueError("Official roster article structure changed")
    return names


def player_ref(link):
    player = parse_qs(urlsplit(link.get("href", "")).query).get("player", [None])[0]
    if player is None or not str(player).isdigit():
        raise ValueError("Missing player identifier")
    return f"snooker:{player}", clean(link.get("title") or link.get_text(" ", strip=True))


def parse_roster(raw, season, source):
    soup = soup_of(raw)
    table = soup.select_one("table#maintourplayers")
    if table is None:
        raise ValueError(f"赛季职业名册结构不可识别：{source}")
    players = []
    for row in table.select("tr.gradeA"):
        link = row.select_one("td.player a[href*='player=']")
        if not link:
            continue
        player_id, name = player_ref(link)
        nation = row.select_one("td.nationality")
        born = row.select("td.born")
        players.append({"id": player_id, "name": name,
                        "nationality": clean(nation.get_text(" ")) if nation else "",
                        "country_code": (link.get("class") or [""])[0],
                        "born": clean(born[-1].get_text()) if born else "",
                        "seasons": [season], "roster_sources": [source],
                        "profile_url": urljoin(BASE, link["href"]), "photo": None})
    if len(players) < 100:
        raise ValueError(f"职业名册只有{len(players)}人，停止以免空页覆盖完整数据")
    return players


def parse_calendar(raw, season, source):
    table = soup_of(raw).select_one("table#diary")
    if table is None:
        raise ValueError(f"赛事日历结构不可识别：{source}")
    headers = [clean(th.get_text()).casefold() for th in table.select("tr")[0].select("th")]
    events = []
    for row in table.select("tr.gradeA"):
        cells = row.find_all("td", recursive=False)
        values = dict(zip(headers, cells))
        if "tour" not in values or clean(values["tour"].get_text()) != "Main":
            continue
        kind = clean(values["type"].get_text()) if "type" in values else ""
        name_cell = values.get("name")
        link = name_cell.select_one("a[href*='event=']") if name_cell else None
        if link is None:
            continue
        name = clean(link.get_text(" "))
        # Q School entrants are amateurs competing for cards, not pro-tour matches.
        if "school" in name.casefold() or kind.casefold() in ("amateur", "exhibition"):
            continue
        event_id = parse_qs(urlsplit(link["href"]).query)["event"][0]
        start = clean(values["start"].get_text()).replace(".", "-")
        end = clean(values["end"].get_text()).replace(".", "-")
        events.append({"id": event_id, "name": name, "season": season,
                       "start": start, "end": end, "type": kind,
                       "url": f"{BASE}/res/index.asp?template=22&event={event_id}",
                       "calendar_source": source})
    if not events:
        raise ValueError("Main Tour calendar is empty; do not overwrite existing data")
    return events


def parse_results(raw, event, *, as_of=None):
    """Only the public *Results* table is treated as completed results.

    Timestamp means result registration at source, not a claimed exact finish time.
    Unknown dates/statuses are quarantined instead of guessed from event end date.
    """
    soup = soup_of(raw)
    if soup.title and normalized_name(event["name"]) not in normalized_name(soup.title.get_text()):
        raise ValueError(f"来源返回了其他赛事：{soup.title.get_text()}")
    table = soup.select_one("table#latest")
    if table is None:
        # A future event has no results; an error page is a parser error.
        if "foul and a miss" in soup.get_text(" ").casefold():
            raise ValueError("Source returned an error page")
        raise ValueError("Missing completed-results table #latest")
    cutoff = as_of or date.today()
    matches, issues, skipped, observed, row_events = [], [], Counter(), [], {}
    for row in table.select("tr.gradeA.oneonone"):
        links = row.select("td.player > a[href*='player=']")
        if len(links) != 2:
            issues.append({"reason": "two_players_required", "row": clean(row.get_text(" "))[:200]})
            continue
        players = [player_ref(link) for link in links]
        round_cell = row.select_one("td.round")
        round_name = clean(round_cell.get_text(" ")) if round_cell else ""
        round_id = next((c for c in row.get("class", []) if re.fullmatch(r"round\d+", c)), "unknown")
        round_link = round_cell.select_one("a[href]") if round_cell else None
        actual_event = parse_qs(urlsplit(round_link["href"]).query).get("event", [event["id"]])[0] if round_link else event["id"]
        wst_link = row.select_one("a[href*='wst.tv/match-centre/']")
        # Some public rows reuse the same WST details UUID for two *different*
        # matches (including a walkover). Use source event/round/player identity;
        # keep the WST URL as provenance, never as an unquestioned unique key.
        # UUID plus both players distinguishes repeated meetings within one group
        # and also survives erroneous reuse of a UUID for an unrelated walkover.
        detail_id = urlsplit(wst_link["href"]).path.rstrip("/").split("/")[-1] if wst_link else None
        stamp_cell = row.select_one("td.time span[data-localtime-format]")
        fallback_stamp = stamp_cell.get_text(strip=True) if stamp_cell else "unknown"
        identity = ("wst", detail_id, *sorted(p[0] for p in players)) if detail_id else (
            str(actual_event), round_id, *sorted(p[0] for p in players), fallback_stamp)
        match_id = "snooker:" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
        observed.append(match_id)
        row_events[match_id] = str(actual_event)
        score_cells = (row.select_one(".first-score"), row.select_one(".last-score"))
        score_text = [clean(cell.get_text()) if cell else "" for cell in score_cells]
        next_row = row.find_next_sibling("tr")
        note = clean(next_row.get_text(" ")) if next_row and "info" in next_row.get("class", []) else ""
        score_blob = " ".join(clean(cell.get_text()) for cell in row.select("td.score,td.first-score,td.last-score")).casefold()
        unplayed_note = re.search(r"\b(?:match|fixture)\s+(?:was\s+)?(?:not played|cancelled|abandoned)\b", note.casefold())
        if re.search(r"\bw\s*/?\s*o\b|walk.?over", score_blob) or unplayed_note:
            skipped["walkover_or_unplayed"] += 1
            continue
        if not all(value.isdigit() for value in score_text):
            issues.append({"reason": "unknown_score", "players": [p[1] for p in players],
                           "scores": score_text})
            continue
        scores = list(map(int, score_text))
        if sum(scores) == 0:
            skipped["zero_zero_unplayed"] += 1
            continue
        stamp = row.select_one("td.time span[data-localtime-format]")
        stamp_text = stamp.get_text(strip=True) if stamp else ""
        try:
            registered = datetime.fromisoformat(stamp_text.replace("Z", "+00:00"))
            if registered.tzinfo is None:
                registered = registered.replace(tzinfo=timezone.utc)
        except ValueError:
            issues.append({"reason": "unknown_registration_date", "players": [p[1] for p in players]})
            continue
        if registered.date() > cutoff:
            skipped["after_cutoff"] += 1
            continue
        nations = row.select("td.nationality img")
        matches.append({"id": match_id, "a": players[0][0], "b": players[1][0],
                        "a_name": players[0][1], "b_name": players[1][1],
                        "a_nationality": nations[0].get("alt", "") if nations else "",
                        "b_nationality": nations[1].get("alt", "") if len(nations) > 1 else "",
                        "score": 1.0 if scores[0] > scores[1] else 0.0 if scores[0] < scores[1] else 0.5,
                        "frame_scores": scores, "date": registered.date().isoformat(),
                        "reported_at": registered.isoformat(), "date_precision": "source_registration",
                        "event_id": event["id"], "source_event_id": actual_event, "event": event["name"],
                        "season": event["season"], "round": round_name, "round_id": round_id,
                        "source": event["url"], "wst_match_url": wst_link["href"] if wst_link else None})
    ids = [match["id"] for match in matches]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate source match identity; requires parser review")
    # Do not silently accept the first page of a paginated event.
    pagination = [a["href"] for a in soup.select("a[href]")
                  if re.search(r"[?&](?:page|offset)=", a["href"], re.I)
                  and f"event={event['id']}" in a["href"]]
    return matches, {"matches": len(matches), "issues": issues, "skipped": dict(skipped),
                     "pagination": list(dict.fromkeys(pagination)), "observed_rows": observed,
                     "row_events": row_events}


def result_links(raw):
    links = {}
    for link in soup_of(raw).select("a[href*='template=22']"):
        event_id = parse_qs(urlsplit(link.get("href", "")).query).get("event", [None])[0]
        if event_id is None:
            continue
        following = str(link.next_sibling or "")
        count = re.search(r"\((\d[\d ,]*)\)", following)
        value = int(count[1].replace(",", "").replace(" ", "")) if count else None
        if event_id not in links or value is not None:
            links[event_id] = value
    return links


class CoverageError(ValueError):
    def __init__(self, message, matches, summary, draw):
        super().__init__(message)
        self.matches, self.summary, self.draw = matches, summary, draw


def _snooker_event_results(client, event, *, as_of, ttl, force=False):
    """Recover 200-result truncation through public child-group Results links."""
    raw = client.get(event["url"], ttl=ttl, force=force)
    matches, summary = parse_results(raw, event, as_of=as_of)
    draw_url = f"{BASE}/res/index.asp?event={event['id']}"
    draw = client.get(draw_url, ttl=ttl, force=force)
    links = result_links(draw)
    expected = links.get(str(event["id"]))
    observed = set(summary["observed_rows"])
    row_events = dict(summary["row_events"])
    by_id = {match["id"]: match for match in matches}
    pages = [event["url"]]
    if expected is not None and len(observed) < expected:
        for child_id in sorted(links):
            if child_id == str(event["id"]):
                continue
            if len(observed) >= expected:
                break
            child_expected = links[child_id]
            if child_expected is not None and sum(e == str(child_id) for e in row_events.values()) >= child_expected:
                continue
            child = {**event, "id": child_id,
                     "url": f"{BASE}/res/index.asp?template=22&event={child_id}"}
            child_raw = client.get(child["url"], ttl=ttl, force=force)
            child_matches, child_summary = parse_results(child_raw, child, as_of=as_of)
            observed.update(child_summary["observed_rows"])
            row_events.update(child_summary["row_events"])
            pages.append(child["url"])
            summary["issues"].extend(child_summary["issues"])
            for match in child_matches:
                match["event_id"] = event["id"]
                previous = by_id.get(match["id"])
                if previous and (previous["frame_scores"] != match["frame_scores"]):
                    raise ValueError("Parent/child score conflict; refresh required")
                by_id[match["id"]] = match
    if expected is not None and len(observed) != expected:
        raise CoverageError(f"结果覆盖不完整：已核实{len(observed)}行，来源应有{expected}行",
                            list(by_id.values()), summary, draw)
    if expected is None and len(observed) >= 200:
        raise ValueError("200-result cap reached without verifiable full event count")
    summary.update(matches=len(by_id), source_rows=len(observed), expected_results=expected,
                   pages=pages, complete_count_verified=expected is not None)
    summary.pop("observed_rows", None)
    summary.pop("row_events", None)
    return list(by_id.values()), summary


def fetch_event_results(client, event, *, as_of, ttl, force=False):
    try:
        return _snooker_event_results(client, event, as_of=as_of, ttl=ttl, force=force)
    except ValueError as error:
        if isinstance(error, CoverageError):
            matches, summary, draw = error.matches, error.summary, error.draw
        else:
            matches, summary = [], {"issues": [], "skipped": {}, "pages": []}
            draw = client.get(f"{BASE}/res/index.asp?event={event['id']}", ttl=ttl, force=force)
        try:
            return recover_official_results(client, event, matches, summary, draw,
                                            as_of=as_of, ttl=ttl, force=force)
        except Exception as recovery_error:
            raise ValueError(f"{error}; WST补源：{recovery_error}") from recovery_error


def recover_official_results(client, event, matches, summary, draw, *, as_of, ttl, force=False):
    """Resolve source gaps from WST's own publicly used match/tournament JSON.

    HTML draw gives immutable participants/UUIDs. Both WST final status and score
    must agree. Official scheduled-start date is labelled explicitly, never
    invented as a finish/registration timestamp. All raw responses stay cached.
    """
    soup = soup_of(draw)
    expected = result_links(draw).get(str(event["id"]))
    if expected is None:
        raise ValueError("No verified total to validate official recovery")
    targets, excluded, excluded_without_detail = {}, 0, 0
    for row in soup.select("table#event tr.gradeA.oneonone"):
        detail = row.select_one("a.scores[href*='wst.tv/match-centre/']")
        players = row.select("td.player > a[href*='player=']")
        if len(players) != 2:
            continue
        identifier = urlsplit(detail["href"]).path.rstrip("/").split("/")[-1] if detail else None
        refs = [player_ref(link) for link in players]
        score_cells = (row.select_one(".first-score"), row.select_one(".last-score"))
        score_text = [clean(cell.get_text()) if cell else "" for cell in score_cells]
        if re.search(r"\bw\s*/?\s*o\b", clean(row.get_text(" ")).casefold()):
            if identifier:
                targets[identifier] = {"excluded": True}
            else:
                excluded_without_detail += 1
            excluded += 1
            continue
        if not identifier:
            continue
        if not all(s.isdigit() for s in score_text) or sum(map(int, score_text)) == 0:
            continue
        targets[identifier] = {"refs": refs, "scores": list(map(int, score_text)),
                               "wst_url": detail["href"]}
    if len(targets)+excluded_without_detail != expected:
        raise ValueError(f"Official draw identities cover {len(targets)+excluded_without_detail}/{expected} results")
    known = {urlsplit(m["wst_match_url"]).path.rstrip("/").split("/")[-1]: m
             for m in matches if m.get("wst_match_url")}
    needed = {key for key, value in targets.items() if not value.get("excluded") and key not in known}
    urls, recovered, withheld_future = [], 0, 0

    def accept(identifier, attributes, source, season):
        nonlocal recovered, withheld_future
        if identifier not in needed:
            return
        target = targets[identifier]
        if attributes.get("status") != "Completed":
            raise ValueError(f"WST has not confirmed completion: {identifier}")
        if season is not None and int(season) != event["season"]:
            raise ValueError("Official season does not match calendar season")
        home, away = attributes.get("homePlayer") or {}, attributes.get("awayPlayer") or {}
        names = [clean(f"{p.get('firstName') or ''} {p.get('surname') or ''}") for p in (home,away)]
        refs = target["refs"]
        normalized = [normalized_name(name) for name in names]
        expected_names = [normalized_name(ref[1]) for ref in refs]
        if normalized == expected_names:
            scores = [attributes["homePlayerScore"], attributes["awayPlayerScore"]]
        elif normalized[::-1] == expected_names:
            scores = [attributes["awayPlayerScore"], attributes["homePlayerScore"]]
        else:
            raise ValueError(f"Official participants disagree: {names} vs {expected_names}")
        scores = [int(value) for value in scores]
        if scores != target["scores"]:
            raise ValueError(f"Official score disagreement: {identifier}")
        stamp = datetime.fromisoformat(attributes["startDateTime"].replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        if not date(event["season"],5,1) <= stamp.date() <= date(event["season"]+1,6,30):
            raise ValueError("Official scheduled date outside requested season")
        needed.remove(identifier)
        if stamp.date() > as_of:
            withheld_future += 1
            return
        identity = ("wst",identifier,*sorted(ref[0] for ref in refs))
        match_id = "snooker:"+hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
        known[identifier] = {"id":match_id,"a":refs[0][0],"b":refs[1][0],
            "a_name":refs[0][1],"b_name":refs[1][1],"a_nationality":"","b_nationality":"",
            "frame_scores":scores,"score":1.0 if scores[0]>scores[1] else 0.0 if scores[0]<scores[1] else .5,
            "date":stamp.date().isoformat(),"scheduled_start":stamp.isoformat(),
            "date_precision":"official_scheduled_start", "reported_at":None,
            "event_id":event["id"],"source_event_id":event["id"],"event":event["name"],
            "season":event["season"],"round":attributes.get("round", ""),
            "source":source,"wst_match_url":target["wst_url"]}
        recovered += 1

    used_tournaments = set()
    while needed:
        identifier = sorted(needed)[0]
        source = f"https://matches.snooker.web.gc.wstservices.co.uk/v2/{identifier}"
        payload = json.loads(client.get(source, ttl=ttl, force=force))
        attributes = payload["data"]["attributes"]
        urls.append(source)
        season = (attributes.get("tournament") or {}).get("season")
        accept(identifier, attributes, source, season)
        tournament = attributes.get("tournamentID")
        if len(needed) > 8 and tournament and tournament not in used_tournaments:
            used_tournaments.add(tournament)
            tournament_url = f"https://tournaments.snooker.web.gc.wstservices.co.uk/v2/{tournament}"
            bulk = json.loads(client.get(tournament_url, ttl=ttl, force=force))["data"]["attributes"]
            urls.append(tournament_url)
            for match in bulk.get("matches", []):
                accept(match.get("matchID"), match, tournament_url, bulk.get("season"))
    summary = {**summary, "matches":len(known),"source_rows":expected,
               "expected_results":expected,"complete_count_verified":True,
               "pages":list(dict.fromkeys(summary.get("pages",[])+urls)),
               "official_recovered":recovered,"withheld_future":withheld_future,
               "skipped":{**summary.get("skipped",{}),"walkover_or_unplayed":excluded},
               "issues":[],"pagination":[],"recovery":"WST completed status + draw score cross-check"}
    summary.pop("observed_rows",None)
    summary.pop("row_events",None)
    return list(known.values()),summary


def enrich_portraits(players, wst_payload):
    by_name = defaultdict(list)
    for item in wst_payload.get("data", []):
        attributes = item.get("attributes", {})
        name = clean(f"{attributes.get('firstName') or ''} {attributes.get('surname') or ''}")
        by_name[normalized_name(name)].append((item, attributes))
    for player in players.values():
        matches = by_name.get(normalized_name(player["name"]), [])
        if len(matches) != 1:
            continue
        item, attributes = matches[0]
        media = attributes.get("media") or {}
        image = media.get("leftSide") or media.get("profile")
        if image and re.fullmatch(r"[\w.-]+\.(?:png|jpg|jpeg|webp)", image, re.I):
            player["photo"] = f"https://images.gc.wstservices.co.uk/fit-in/400x400/{image}"
            player["photo_source"] = "https://www.wst.tv/players/"
        slug = attributes.get("playerSlug")
        if slug and re.fullmatch(r"[\w-]+", slug):
            player["wst_url"] = f"https://www.wst.tv/players/{slug}/"
        player["wst_id"] = item["id"]
    return players


def portrait_filename(url):
    extension = Path(urlsplit(url).path).suffix.lower()
    if extension not in (".png", ".jpg", ".jpeg", ".webp"):
        raise ValueError("Unsupported portrait type")
    return hashlib.sha256(url.encode()).hexdigest()+extension


def cache_portraits(players, client, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    errors = []
    for player in players.values():
        url = player.get("photo")
        if not url or urlsplit(url).netloc != "images.gc.wstservices.co.uk":
            continue
        target = directory / portrait_filename(url)
        if target.is_file():
            continue
        try:
            raw = client.get(url, ttl=2592000)
            if len(raw) > 2_000_000 or not (raw.startswith(b"\x89PNG\r\n") or raw.startswith(b"\xff\xd8")
                                           or (raw.startswith(b"RIFF") and raw[8:12] == b"WEBP")):
                raise ValueError("Invalid or oversized source portrait")
            temporary = target.with_suffix(".tmp")
            temporary.write_bytes(raw)
            temporary.replace(target)
        except Exception as error:
            errors.append({"player": player["name"], "url": url, "error": str(error)})
    return errors


def sync_professionals(store, client, *, seasons=SEASONS, as_of=None, progress=None, force=False):
    cutoff = as_of or date.today()
    progress = progress or (lambda **_: None)
    with store.connect() as db:
        players = {row["id"]: json.loads(row["payload"]) for row in db.execute("SELECT * FROM pro_players")}
    errors, coverage, events, roster_counts, roster_checks = [], [], [], {}, []
    for season in seasons:
        progress(message=f"读取 {season}/{str(season+1)[-2:]} 职业名册和日历")
        roster_url = f"{BASE}/res/index.asp?season={season}&template=38"
        calendar_url = f"{BASE}/res/index.asp?season={season}&template=2"
        try:
            roster = parse_roster(client.get(roster_url, force=force), season, roster_url)
            roster_counts[str(season)] = len(roster)
            for item in roster:
                old = players.get(item["id"], {})
                item["seasons"] = sorted(set(old.get("seasons", [])) | {season})
                item["roster_sources"] = sorted(set(old.get("roster_sources", []) + [roster_url]))
                players[item["id"]] = {**old, **item, "photo": old.get("photo")}
            official_url = OFFICIAL_ROSTERS[season]
            try:
                official_names = parse_official_names(client.get(official_url, force=force))
                by_name = {normalized_name(p["name"]): p for p in players.values()}
                unmatched = []
                for name in official_names:
                    item = by_name.get(normalized_name(name))
                    if item is None and name == "Michael White":
                        item = {"id": "snooker:171", "name": name, "nationality": "Wales",
                                "country_code": "wal", "seasons": [], "roster_sources": [],
                                "photo": None, "profile_url": f"{BASE}/res/index.asp?player=171"}
                        players[item["id"]] = item
                    if item is None:
                        unmatched.append(name)
                        continue
                    item["seasons"] = sorted(set(item["seasons"]) | {season})
                    item["roster_sources"] = sorted(set(item.get("roster_sources", [])) | {official_url})
                roster_checks.append({"season": season, "source": official_url,
                                      "official_names": len(official_names), "unmatched": unmatched})
                if unmatched:
                    errors.append({"season": season, "error": "官方名册仍有未匹配球员", "players": unmatched})
                roster_counts[str(season)] = sum(season in p["seasons"] for p in players.values())
            except Exception as error:
                errors.append({"season": season, "source": official_url, "error": str(error)})
            events.extend(parse_calendar(client.get(calendar_url, force=force), season, calendar_url))
        except Exception as error:
            errors.append({"season": season, "error": f"{type(error).__name__}: {error}"})
    try:
        payload = json.loads(client.get(WST_PLAYERS, force=force))
        if payload.get("links", {}).get("next"):
            raise ValueError("WST portrait response is paginated; do not claim complete portraits")
        enrich_portraits(players, payload)
    except Exception as error:
        errors.append({"source": "WST portraits", "error": str(error)})
    eligible_events = [event for event in events if event["start"] <= cutoff.isoformat()]
    for number, event in enumerate(eligible_events):
        progress(message=f"{number+1}/{len(eligible_events)} · {event['name']}",
                 done=number, total=len(eligible_events))
        try:
            # Historic completed events are cached for a week. Active events are
            # checked each sync; force refresh can also pick up old corrections.
            ttl = 604800 if event["end"] < cutoff.isoformat() else 900
            matches, summary = fetch_event_results(client, event, ttl=ttl, force=force, as_of=cutoff)
            if summary["pagination"]:
                raise ValueError("Event results are paginated; incomplete event withheld")
            for match in matches:
                for side in ("a", "b"):
                    player_id = match[side]
                    if player_id not in players:
                        # Amateur wildcards still need a rating as opponents, but
                        # do not enter the professional-roster leaderboard.
                        players[player_id] = {"id": player_id, "name": match[f"{side}_name"],
                                              "nationality": match[f"{side}_nationality"],
                                              "seasons": [], "roster_sources": [], "photo": None}
            # Successful source refresh replaces this event transactionally;
            # failed sources keep their previously valid results.
            with store.connect() as db:
                old = db.execute("SELECT id,payload FROM pro_matches WHERE season=?", (event["season"],)).fetchall()
                for row in old:
                    if json.loads(row["payload"]).get("event_id") == event["id"]:
                        db.execute("DELETE FROM pro_matches WHERE id=?", (row["id"],))
                for match in matches:
                    db.execute("INSERT OR REPLACE INTO pro_matches VALUES (?,?,?,?)",
                               (match["id"], match["season"], match["date"],
                                json.dumps(match, ensure_ascii=False)))
            coverage.append({**event, **summary, "status": "ok" if not summary["issues"]
                             and summary["complete_count_verified"] else "partial"})
        except Exception as error:
            errors.append({"event": event["name"], "url": event["url"], "error": str(error)})
            coverage.append({**event, "status": "error", "error": str(error)})
    # Apply portraits to wildcard identities discovered while parsing events too.
    if "payload" in locals():
        enrich_portraits(players, payload)
    with store.connect() as db:
        for player in players.values():
            db.execute("INSERT OR REPLACE INTO pro_players VALUES (?,?)",
                       (player["id"], json.dumps(player, ensure_ascii=False)))
    progress(message="缓存官方头像，核对数据覆盖")
    portrait_errors = cache_portraits(players, client, store.path.parent / "portraits")
    summary = {"checked": utc_now(), "as_of": cutoff.isoformat(), "seasons": list(seasons),
               "roster_counts": roster_counts, "roster_checks": roster_checks,
               "coverage": coverage, "errors": errors,
               "events_requested": len(eligible_events),
               "events_parsed": sum(c["status"] in ("ok", "partial") for c in coverage),
               "complete": not errors and all(c["status"] == "ok" for c in coverage),
               "portrait_errors": portrait_errors,
               "timestamp_semantics": "source registration dates; WST gap recovery uses labelled official scheduled-start dates, never claimed exact finish times"}
    store.put("pro_sync", summary)
    return summary


def _outcome_board(store, season=None):
    with store.connect() as db:
        players = {row["id"]: json.loads(row["payload"]) for row in db.execute("SELECT * FROM pro_players")}
        all_matches = [json.loads(row["payload"]) for row in db.execute("SELECT * FROM pro_matches ORDER BY date,id")]
    summary = store.get("pro_sync", {})
    cutoff = summary.get("as_of", date.today().isoformat())
    if season is not None:
        season = int(season)
        if season not in SEASONS:
            raise ValueError("Unknown season")
        # A season view keeps carried Elo through that season, but its W/L/D
        # statistics refer only to that selected season.
        eligible = [m for m in all_matches if m["season"] <= season and m["date"] <= cutoff]
        displayed = [m for m in eligible if m["season"] == season]
    else:
        eligible = [m for m in all_matches if m["date"] <= cutoff]
        displayed = eligible
    ratings, histories = chronological_elo(eligible)
    statistics = defaultdict(lambda: {"wins": 0, "losses": 0, "draws": 0, "frames_won": 0,
                                      "frames_lost": 0, "form": [], "matches": []})
    for match in displayed:
        for side, other, flip in (("a", "b", False), ("b", "a", True)):
            player = statistics[match[side]]
            score = 1-match["score"] if flip else match["score"]
            outcome = "W" if score == 1 else "L" if score == 0 else "D"
            player[{"W": "wins", "L": "losses", "D": "draws"}[outcome]] += 1
            frames = match["frame_scores"][::-1] if flip else match["frame_scores"]
            player["frames_won"] += frames[0]
            player["frames_lost"] += frames[1]
            player["form"].append(outcome)
            player["matches"].append({"id": match["id"], "date": match["date"], "event": match["event"],
                                       "round": match["round"], "opponent": match[f"{other}_name"],
                                       "opponent_id": match[other], "scores": frames, "outcome": outcome,
                                       "source": match["source"], "wst_url": match.get("wst_match_url")})
    board = []
    for player_id, original in players.items():
        if not original.get("seasons") or (season is not None and season not in original["seasons"]):
            continue
        original = dict(original)
        if original.get("photo"):
            name = portrait_filename(original["photo"])
            if (store.path.parent / "portraits" / name).is_file():
                original["photo_remote"] = original["photo"]
                original["photo"] = "/portraits/"+name
        stats = statistics[player_id]
        games = stats["wins"] + stats["losses"] + stats["draws"]
        board.append({**original, **stats, "form": stats["form"][-5:],
                      "matches": list(reversed(stats["matches"])), "games": games,
                      "rating": round(ratings.get(player_id, 1500.0), 1),
                      "history": histories.get(player_id, []), "unit": "match",
                      "provisional": len(histories.get(player_id, [])) < 15,
                      "win_rate": stats["wins"] / games if games else None,
                      "score_rate": (stats["wins"] + stats["draws"] / 2) / games if games else None})
    # Unplayed players stay present but are not misleadingly placed above
    # professionals whose observed results put them below the 1500 initial prior.
    board.sort(key=lambda p: (not p["history"], -p["rating"], p["name"]))
    for rank, player in enumerate(board, 1):
        player["rank"] = rank if player["history"] else None
    return {"players": board, "season": season, "seasons": list(SEASONS), "as_of": cutoff,
            "unit": "match", "matches": len(displayed), "rated_matches": len(eligible),
            "roster_size": len(board), "photo_count": sum(bool(p.get("photo")) for p in board),
            "method": {"initial": 1500, "k": 24, "start_season": 2024,
                       "same_day": "batch", "walkovers": "excluded", "season_reset": False,
                       "scope": "Main Tour one-on-one results; amateurs included as opponents only",
                       "human_ai_comparable": False}, "sync": summary, "updated": utc_now()}


def professional_board(store, season=None, mode='outcome'):
    if mode not in ('outcome','performance'):
        raise ValueError('Unknown professional rating mode')
    board = _outcome_board(store,season)
    board.update(mode='outcome',rating_label='胜负 Elo')
    if mode == 'outcome':
        return board
    from .details import read_details
    from .performance import apply_performance
    with store.connect() as db:
        matches = [json.loads(r['payload']) for r in db.execute('SELECT payload FROM pro_matches ORDER BY date,id')]
    matches = [m for m in matches if m['date'] <= board['as_of'] and (season is None or m['season'] <= int(season))]
    return apply_performance(board,matches,read_details(store,matches))
