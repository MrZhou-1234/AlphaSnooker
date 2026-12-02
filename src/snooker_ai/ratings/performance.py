"""Experimental frame rating with strictly past-only, validated performance features.

The legacy match Elo is untouched. No hand-awarded century or point bonuses:
optional feature weights are learned against future frame results and enabled
only after a chronological holdout improves both log loss and Brier score.
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import date

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

VERSION = 'performance-v1'
FEATURES = ('match_elo', 'frame_elo', 'recent_frame_elo', 'fifty_plus_rate',
            'century_rate', 'points_per_frame')
BASELINE = np.array([0., 1., 0., 0., 0., 0.])
LN10 = math.log(10)


def frame_features(matches, details):
    """Features for each match are captured before *any* result on its date.

    Aggregated final scores supply counts, not invented per-frame chronology.
    Match/frames/recent ratings update separately; auxiliary statistics only
    enter the feature state after their match has been played.
    """
    skills = defaultdict(lambda: np.array([1500., 1500., 1500.]))
    auxiliary = defaultdict(lambda: np.zeros(4))  # frames, 50+, 100+, points
    histories, rows = defaultdict(list), []
    days = defaultdict(list)
    for match in matches:
        scores = match.get('frame_scores')
        if (not isinstance(scores, list) or len(scores) != 2
                or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in scores)
                or not sum(scores) or match['a'] == match['b']):
            raise ValueError('Invalid frame score for performance rating')
        days[match['date']].append(match)

    def vector(player):
        raw = auxiliary[player]
        # Explicit neutral priors for sparse/missing data; not claimed observations.
        rates = np.array([(raw[1]+.3*30)/(raw[0]+30),
                          (raw[2]+.08*30)/(raw[0]+30),
                          (raw[3]+60*30)/(raw[0]+30)])
        return np.concatenate(((skills[player]-1500)/400,
            (rates-np.array([.3,.08,60]))/np.array([.3,.08,30])))

    last_day = None
    for day in sorted(days):
        if last_day:
            elapsed = (date.fromisoformat(day)-date.fromisoformat(last_day)).days
            decay = .5**(elapsed/180)
            for values in skills.values():
                values[2] = 1500+(values[2]-1500)*decay
            for values in auxiliary.values():
                values *= decay
        last_day = day
        delta = defaultdict(lambda: np.zeros(3))
        changes, touched = [], set()
        for match in sorted(days[day], key=lambda m:m['id']):
            a,b = match['a'],match['b']
            w,l = match['frame_scores']
            n = w+l
            features = vector(a)-vector(b)
            rows.append({'date':day,'x':features,'wins':w,'frames':n,
                         'aux_ready':min(auxiliary[a][0],auxiliary[b][0]) >= 20})
            p = expit(LN10*(skills[a]-skills[b])/400)
            d = np.array([24*(match['score']-p[0]),4*(w-n*p[1]),6*(w-n*p[2])])
            delta[a] += d
            delta[b] -= d
            touched.update((a,b))
            detail = details.get(match['id'])
            if detail:
                for i,player in enumerate((a,b)):
                    values = detail['players'][i]
                    changes.append((player,np.array([n,values['fifty_plus'],
                                        values['centuries'],values['points']],dtype=float)))
        for player,change in delta.items():
            skills[player] += change
        for player,change in changes:
            auxiliary[player] += change
        for player in sorted(touched):
            histories[player].append({'date':day,'features':vector(player).tolist()})
    return rows, {p:vector(p) for p in skills}, dict(histories)


def _loss(coefficients, x, wins, totals):
    z = LN10*x.dot(coefficients)
    return float(np.sum(totals*np.logaddexp(0,z)-wins*z)/totals.sum())


def _brier(coefficients, x, wins, totals):
    p = expit(LN10*x.dot(coefficients))
    return float(np.sum(wins*(1-p)**2+(totals-wins)*p**2)/totals.sum())


def _fit(x, wins, totals, count):
    def objective(c):
        z = LN10*x[:,:count].dot(c)
        regularizer = .002*np.sum((c-BASELINE[:count])**2)
        loss = np.sum(totals*np.logaddexp(0,z)-wins*z)/totals.sum()+regularizer
        grad = LN10*x[:,:count].T.dot(totals*expit(z)-wins)/totals.sum()
        return float(loss),grad+.004*(c-BASELINE[:count])
    result = minimize(objective,BASELINE[:count],jac=True,bounds=[(0,3)]*count,
                      method='L-BFGS-B',options={'maxiter':150,'ftol':1e-10})
    if not result.success or not np.all(np.isfinite(result.x)):
        raise ValueError('Performance calibration did not converge')
    return np.pad(result.x,(0,6-count))


def calibrate(rows):
    info = {'version':VERSION,'status':'frame_baseline','weights':dict(zip(FEATURES,BASELINE)),
            'validation':None,'auxiliary_enabled':False,
            'reason':'insufficient_chronological_data','experimental':True}
    if len(rows) < 500:
        return BASELINE.copy(),info
    cutoff = rows[max(1,int(len(rows)*.8))]['date']
    train = np.array([r['date'] < cutoff for r in rows])
    if train.sum() < 300 or (~train).sum() < 100:
        return BASELINE.copy(),info
    x = np.asarray([r['x'] for r in rows])
    wins = np.asarray([r['wins'] for r in rows],dtype=float)
    totals = np.asarray([r['frames'] for r in rows],dtype=float)
    baseline_loss = _loss(BASELINE,x[~train],wins[~train],totals[~train])
    baseline_brier = _brier(BASELINE,x[~train],wins[~train],totals[~train])
    candidates = [(3,_fit(x[train],wins[train],totals[train],3))]
    ready = np.array([r['aux_ready'] for r in rows])
    if (ready & train).sum() >= 200 and (ready & ~train).sum() >= 40:
        candidates.append((6,_fit(x[train],wins[train],totals[train],6)))
    evaluations = []
    selected = None
    for count,coefficients in candidates:
        loss = _loss(coefficients,x[~train],wins[~train],totals[~train])
        brier = _brier(coefficients,x[~train],wins[~train],totals[~train])
        accepted = loss <= baseline_loss-.001 and brier <= baseline_brier
        evaluations.append({'features':count,'frame_log_loss':round(loss,6),
                            'frame_brier':round(brier,6),'accepted':accepted})
        if accepted and (selected is None or loss < selected[0]-.0005):
            selected = (loss,count)
    info['validation'] = {'split_date':cutoff,'train_matches':int(train.sum()),
        'holdout_matches':int((~train).sum()),'baseline_frame_log_loss':round(baseline_loss,6),
        'baseline_frame_brier':round(baseline_brier,6),'candidates':evaluations,
        'scope':'one chronological holdout, conditional on current dataset; experimental'}
    coefficients = BASELINE.copy()
    if selected:
        count = selected[1]
        coefficients = _fit(x,wins,totals,count)
        info.update(status='calibrated',reason='chronological_holdout_improved',
                    auxiliary_enabled=count == 6 and bool(np.any(coefficients[3:] > .001)))
    else:
        info['reason'] = 'holdout_did_not_improve'
    info['weights'] = {key:round(float(value),6) for key,value in zip(FEATURES,coefficients)}
    return coefficients,info


def detailed_statistics(matches,details):
    stats = defaultdict(lambda:{'covered_matches':0,'covered_frames':0,'fifty_plus':0,
        'centuries':0,'points':0,'highest_break':None,'shots':0,'shot_seconds':0.})
    for match in matches:
        detail = details.get(match['id'])
        if not detail:
            continue
        for i,player in enumerate((match['a'],match['b'])):
            result,values = stats[player],detail['players'][i]
            result['covered_matches'] += 1
            result['covered_frames'] += sum(match['frame_scores'])
            for key in ('fifty_plus','centuries','points'):
                result[key] += values[key]
            if values.get('highest_break') is not None:
                result['highest_break'] = max(result['highest_break'] or 0,values['highest_break'])
            if values.get('shots') and values.get('average_shot_seconds') is not None:
                result['shots'] += values['shots']
                result['shot_seconds'] += values['shots']*values['average_shot_seconds']
    return stats


def apply_performance(board,matches,details):
    rows,vectors,histories = frame_features(matches,details)
    coefficients,model = calibrate(rows)
    shown = matches if board['season'] is None else [m for m in matches if m['season'] == board['season']]
    statistics = detailed_statistics(shown,details)
    for p in board['players']:
        p['outcome_rating'] = p['rating']
        vector = vectors.get(p['id'],np.zeros(6))
        p['rating'] = round(1500+400*float(vector.dot(coefficients)),1)
        p['frame_rating'] = round(1500+400*float(vector[1]),1)
        p['recent_frame_rating'] = round(1500+400*float(vector[2]),1)
        p['unit'] = 'frame'
        p['history'] = [{'date':h['date'],'rating':round(1500+400*float(
            np.array(h['features']).dot(coefficients)),1)} for h in histories.get(p['id'],[])]
        n = p['frames_won']+p['frames_lost']
        s = statistics[p['id']]
        p['performance'] = {**s,'frame_win_rate':p['frames_won']/n if n else None,
            'net_frames':p['frames_won']-p['frames_lost'],
            'coverage':s['covered_matches']/p['games'] if p['games'] else None,
            'fifty_plus_per_frame':s['fifty_plus']/s['covered_frames'] if s['covered_frames'] else None,
            'centuries_per_frame':s['centuries']/s['covered_frames'] if s['covered_frames'] else None,
            'points_per_frame':s['points']/s['covered_frames'] if s['covered_frames'] else None,
            'average_shot_seconds':s['shot_seconds']/s['shots'] if s['shots'] else None,
            'pot_success':None,'long_pot_success':None,'safety_success':None}
        p['rating_components'] = {name:round(400*float(vector[i]*coefficients[i]),1)
                                   for i,name in enumerate(FEATURES)}
        for match in p['matches']:
            detail = details.get(match['id'])
            if detail:
                index = 0 if detail['a'] == p['id'] else 1
                match['performance'] = detail['players'][index]
                match['detail_source'] = detail['source']
    board['players'].sort(key=lambda p:(not p['history'],-p['rating'],p['name']))
    for rank,p in enumerate(board['players'],1):
        p['rank'] = rank if p['history'] else None
    board.update(mode='performance',unit='frame',rating_label='综合等级分（实验）',
        performance_model=model,detail_coverage={
            'matches':sum(m['id'] in details for m in shown),'total':len(shown),
            'fields':['frame_scores','frame_points','fifty_plus','centuries','highest_break','average_shot_seconds'],
            'unavailable':['pot_success','long_pot_success','safety_success']})
    board['method'] = {**board['method'],'k':None,'frame_k':4,'recent_frame_k':6,
        'recent_half_life_days':180,'same_day':'batch','version':VERSION,
        'auxiliary_weights':'learned on past-only features, enabled after chronological holdout improvement',
        'history':'retrospective reconstruction under current calibrated weights',
        'human_ai_comparable':False}
    return board
