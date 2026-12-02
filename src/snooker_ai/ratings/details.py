"""Bounded, resumable collection of verified public WST match statistics."""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from datetime import datetime,timezone
from urllib.parse import urlsplit

from .pro import normalized_name
from .store import utc_now


def _number(value,*,integer=False,maximum=100000):
    if isinstance(value,bool) or value is None:
        raise ValueError('Missing numerical match statistic')
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= maximum or (integer and not value.is_integer()):
        raise ValueError('Invalid numerical match statistic')
    return int(value) if integer else value


def parse_detail(payload,match,url):
    data = payload.get('data') or {}
    a = data.get('attributes') or {}
    uuid = urlsplit(match.get('wst_match_url') or '').path.rstrip('/').split('/')[-1]
    if str(data.get('id')) != uuid or a.get('status') != 'Completed':
        raise ValueError('Official detail identity/status does not match completed result')
    official = [a.get('homePlayer') or {},a.get('awayPlayer') or {}]
    names = [normalized_name(f"{p.get('firstName','')} {p.get('surname','')}") for p in official]
    expected = [normalized_name(match['a_name']),normalized_name(match['b_name'])]
    if names == expected:
        reverse = False
    elif names[::-1] == expected:
        reverse = True
    else:
        raise ValueError('Official detail players disagree with result')
    scores = [_number(a.get('homePlayerScore'),integer=True),_number(a.get('awayPlayerScore'),integer=True)]
    if (scores[::-1] if reverse else scores) != match['frame_scores']:
        raise ValueError('Official detail final score disagrees with result')
    if int((a.get('tournament') or {}).get('season',match['season'])) != match['season']:
        raise ValueError('Official detail season disagrees with result')
    state = (a.get('history') or {}).get('matchData') or {}
    frames = (state.get('matchHistory') or {}).get('frames') or []
    if len(frames) != sum(scores):
        raise ValueError('Official frame history is missing or incomplete')
    points,won,numbers = [0,0],[0,0],set()
    clean_frames = []
    for frame in frames:
        number = _number(frame.get('frameNumber'),integer=True,maximum=100)
        if number in numbers or number < 1:
            raise ValueError('Duplicate or invalid frame number')
        numbers.add(number)
        pair = [_number(frame.get('homePlayerPoints'),integer=True,maximum=1000),
                _number(frame.get('awayPlayerPoints'),integer=True,maximum=1000)]
        if pair[0] == pair[1]:
            raise ValueError('Tied/unfinished frame cannot supply final detail')
        won[0 if pair[0] > pair[1] else 1] += 1
        points = [points[i]+pair[i] for i in range(2)]
        clean_frames.append({'number':number,'points':pair[::-1] if reverse else pair})
    if won != scores or numbers != set(range(1,len(frames)+1)):
        raise ValueError('Frame winners do not reproduce the recorded match score')
    stats = (state.get('matchPlayerStatistics') or {}).get('players') or []
    mapped = {s['homePlayer']:s for s in stats if isinstance(s.get('homePlayer'),bool)}
    if len(mapped) != 2:
        raise ValueError('Official match summary statistics missing')
    players = []
    for i,home in enumerate((True,False)):
        s = mapped[home]
        fifties = _number(s.get('fiftyPlusBreaks'),integer=True,maximum=len(frames)*3)
        centuries = _number(s.get('hundredPlusBreaks'),integer=True,maximum=len(frames))
        total = _number(s.get('totalPoints'),integer=True)
        if total != points[i]:
            raise ValueError('Summary points disagree with complete frame history')
        highest = _number(s.get('highestBreak'),integer=True,maximum=155)
        raw_time = s.get('averageShotTime')
        average = None
        try:
            if raw_time is not None:
                average = _number(str(raw_time).removesuffix('s'),maximum=1000)
        except (TypeError,ValueError):
            pass
        shots = None
        try:
            shots = _number(s.get('shotsTaken'),integer=True)
        except (TypeError,ValueError):
            pass
        players.append({'points':total,'fifty_plus':fifties+centuries,
            'centuries':centuries,'highest_break':highest,'shots':shots,
            'average_shot_seconds':average})
    return {'match_id':match['id'],'a':match['a'],'b':match['b'],
            'players':players[::-1] if reverse else players,'frames':clean_frames,
            'source':url,'checked':utc_now(),'schema':1}


def read_details(store,matches):
    valid = {}
    with store.connect() as db:
        saved = {row['match_id']:json.loads(row['payload']) for row in db.execute('SELECT * FROM pro_details')}
    # A later result correction invalidates old orientation/score-derived detail.
    for match in matches:
        item = saved.get(match['id'])
        if item and item.get('a') == match['a'] and item.get('b') == match['b']:
            scores = [0,0]
            for frame in item.get('frames',[]):
                pair = frame['points']
                scores[0 if pair[0] > pair[1] else 1] += 1
            if scores == match['frame_scores']:
                valid[match['id']] = item
    return valid


def sync_details(store,client,*,limit=40,progress=None,stop=None,force=False):
    if not 1 <= limit <= 500:
        raise ValueError('Detail batch must contain 1..500 requests')
    progress = progress or (lambda **_:None)
    with store.connect() as db:
        matches = [json.loads(r['payload']) for r in db.execute('SELECT payload FROM pro_matches ORDER BY date DESC,id')]
    known = read_details(store,matches)
    failures = store.get('detail_failures',{})
    now = time.time()
    groups = defaultdict(list)
    for m in matches:
        old = known.get(m['id'])
        try:
            age = now-datetime.fromisoformat(old['checked']).astimezone(timezone.utc).timestamp() if old else math.inf
        except (KeyError,TypeError,ValueError):
            age = math.inf
        if m.get('wst_match_url') and (old is None or force or age >= 604800):
            if force or now-failures.get(m['id'],{}).get('time',0) >= 86400:
                groups[m['season']].append(m)
    for group in groups.values():
        group.sort(key=lambda m:m['id'] in known)  # Fill gaps before refreshing old statistics.
    # Interleave seasons instead of collecting only current/high-profile matches.
    pending = []
    while any(groups.values()) and len(pending) < limit:
        for season in sorted(groups,reverse=True):
            if groups[season] and len(pending) < limit:
                pending.append(groups[season].pop(0))
    added,errors = 0,[]
    for i,m in enumerate(pending):
        if stop and stop.is_set():
            break
        progress(message=f'补充比赛表现 {i+1}/{len(pending)} · {m["a_name"]} / {m["b_name"]}')
        uuid = urlsplit(m['wst_match_url']).path.rstrip('/').split('/')[-1]
        url = f'https://matches.snooker.web.gc.wstservices.co.uk/v2/{uuid}'
        try:
            item = parse_detail(json.loads(client.get(url,ttl=604800,force=force)),m,url)
            with store.connect() as db:
                db.execute('INSERT OR REPLACE INTO pro_details VALUES (?,?)',
                           (m['id'],json.dumps(item,ensure_ascii=False)))
            failures.pop(m['id'],None)
            known[m['id']] = item
            added += 1
        except Exception as error:
            message = f'{type(error).__name__}: {error}'
            failures[m['id']] = {'time':now,'error':message,'source':url}
            errors.append({'match_id':m['id'],'error':message,'source':url})
            if getattr(error,'code',None) in (401,403,429):
                break
    store.put('detail_failures',failures)
    summary = {'checked':utc_now(),'added':added,'available':len(known),
               'total_matches':len(matches),'errors':errors,
               'remaining':sum(bool(m.get('wst_match_url')) and m['id'] not in known for m in matches)}
    store.put('detail_sync',summary)
    return summary
