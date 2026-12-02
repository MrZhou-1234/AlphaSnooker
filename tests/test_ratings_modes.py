import copy
import json
from datetime import date,timedelta

import numpy as np
import pytest
from scipy.special import expit

from snooker_ai.ratings.details import parse_detail,read_details,sync_details
from snooker_ai.ratings.math import chronological_elo
from snooker_ai.ratings.performance import BASELINE,calibrate,frame_features
from snooker_ai.ratings.pro import professional_board
from snooker_ai.ratings.server import Dashboard
from snooker_ai.ratings.store import RatingStore


def match(key='m1',scores=(4,0),day='2024-08-01',season=2024):
    return {'id':key,'a':'a','b':'b','a_name':'Judd Trump','b_name':'Shaun Murphy',
        'frame_scores':list(scores),'score':1. if scores[0]>scores[1] else 0. if scores[0]<scores[1] else .5,
        'date':day,'season':season,'event':'Test','round':'Final','source':'https://www.snooker.org/res/',
        'wst_match_url':'https://www.wst.tv/match-centre/'+key}


def populate(store,matches):
    with store.connect() as db:
        for key,name in [('a','Judd Trump'),('b','Shaun Murphy'),('c','Unplayed')]:
            db.execute('INSERT INTO pro_players VALUES (?,?)',(key,json.dumps({'id':key,'name':name,
                'seasons':[2024,2025,2026],'nationality':'England'})))
        for m in matches:
            db.execute('INSERT INTO pro_matches VALUES (?,?,?,?)',(m['id'],m['season'],m['date'],json.dumps(m)))
    store.put('pro_sync',{'as_of':'2026-10-20'})


def detail_fixture(m):
    frames=[]
    for i in range(sum(m['frame_scores'])):
        home=i<m['frame_scores'][0]
        frames.append({'frameNumber':i+1,'homePlayerPoints':70 if home else 10,
                       'awayPlayerPoints':10 if home else 70})
    points=[sum(f[k] for f in frames) for k in ('homePlayerPoints','awayPlayerPoints')]
    attributes={'status':'Completed','homePlayerScore':m['frame_scores'][0],
        'awayPlayerScore':m['frame_scores'][1],'homePlayer':{'firstName':'Judd','surname':'Trump'},
        'awayPlayer':{'firstName':'Shaun','surname':'Murphy'},'tournament':{'season':m['season']},
        'history':{'matchData':{'matchHistory':{'frames':frames},'matchPlayerStatistics':{'players':[
            {'homePlayer':True,'totalPoints':points[0],'fiftyPlusBreaks':2,'hundredPlusBreaks':0,
             'highestBreak':70,'shotsTaken':30,'averageShotTime':'20.0s'},
            {'homePlayer':False,'totalPoints':points[1],'fiftyPlusBreaks':0,'hundredPlusBreaks':0,
             'highestBreak':20,'shotsTaken':30,'averageShotTime':'22s'}]}}}}
    return {'data':{'id':m['id'],'attributes':attributes}}


def save_detail(store,m):
    item=parse_detail(detail_fixture(m),m,'https://matches.snooker.web.gc.wstservices.co.uk/v2/'+m['id'])
    with store.connect() as db:
        db.execute('INSERT INTO pro_details VALUES (?,?)',(m['id'],json.dumps(item)))
    return item


def test_outcome_mode_retains_exact_legacy_results(tmp_path):
    matches=[match(),match('m2',(4,3),'2024-08-02')]
    store=RatingStore(tmp_path/'league.sqlite3')
    populate(store,matches)
    old,_=chronological_elo(matches)
    board=professional_board(store)
    assert board['mode']=='outcome' and board['unit']=='match'
    assert {p['id']:p['rating'] for p in board['players'] if p['history']} == {k:round(v,1) for k,v in old.items()}
    assert all('performance' not in p for p in board['players'])


def test_margin_changes_performance_but_not_outcome(tmp_path):
    results=[]
    for scores in ((4,0),(4,3)):
        store=RatingStore(tmp_path/f'{scores[1]}.sqlite3')
        populate(store,[match(scores=scores)])
        results.append((professional_board(store)['players'][0]['rating'],
                        professional_board(store,mode='performance')['players'][0]['rating']))
    assert results[0][0] == results[1][0]
    assert results[0][1] > results[1][1]


def test_mode_validation_and_server_cache_separation(tmp_path):
    store=RatingStore(tmp_path/'league.sqlite3');populate(store,[match()])
    store.put('dashboard_settings',{'auto':True,'interval':21600})
    dashboard=Dashboard(store,tmp_path,auto=False)
    assert not dashboard.settings['auto'] and store.get('dashboard_settings')['auto']
    old=dashboard.pro_board()
    new=dashboard.pro_board(mode='performance')
    assert old['unit']=='match' and new['unit']=='frame'
    assert old is dashboard.pro_board() and new is dashboard.pro_board(mode='performance')
    with pytest.raises(ValueError):dashboard.pro_board(mode='wrong')


def test_missing_detail_is_unknown_and_unplayed_stays_last(tmp_path):
    store=RatingStore(tmp_path/'league.sqlite3');populate(store,[match()])
    board=professional_board(store,mode='performance')
    a=next(p for p in board['players'] if p['id']=='a')
    assert a['performance']['covered_matches']==0 and a['performance']['points_per_frame'] is None
    assert a['performance']['fifty_plus_per_frame'] is None
    assert not board['performance_model']['auxiliary_enabled']
    assert board['players'][-1]['id']=='c' and board['players'][-1]['rank'] is None


def test_same_day_results_and_features_are_order_independent():
    games=[match('a',(4,0)),match('b',(1,4))]
    one=frame_features(games,{})
    two=frame_features(games[::-1],{})
    for p in one[1]:np.testing.assert_equal(one[1][p],two[1][p])
    assert all(np.all(r['x']==0) for r in one[0])


def test_future_details_do_not_leak_into_previous_features():
    first=match();second=match('m2',day='2024-08-02')
    d=parse_detail(detail_fixture(second),second,'source')
    with_detail=frame_features([first,second],{'m2':d})[0]
    without=frame_features([first,second],{})[0]
    for a,b in zip(with_detail,without):np.testing.assert_equal(a['x'],b['x'])


def test_calibration_can_enable_auxiliary_only_when_future_prediction_improves():
    rng=np.random.default_rng(4)
    rows=[]
    for i in range(1400):
        x=rng.normal(0,.5,6)
        p=expit(np.log(10)*(.8*x[1]+.6*x[3]))
        rows.append({'date':(date(2024,1,1)+timedelta(days=i//4)).isoformat(),
                     'x':x,'wins':int(rng.binomial(8,p)),'frames':8,'aux_ready':True})
    coefficients,info=calibrate(rows)
    assert info['auxiliary_enabled'] and coefficients[3]>.2
    assert info['validation']['holdout_matches']>=100
    assert any(c['accepted'] for c in info['validation']['candidates'])
    assert np.all(coefficients>=0)


def test_small_sample_keeps_frame_baseline():
    coefficients,info=calibrate([{'x':np.zeros(6)}]*100)
    np.testing.assert_equal(coefficients,BASELINE)
    assert info['status']=='frame_baseline' and info['validation'] is None


def test_verified_detail_orientation_and_coverage(tmp_path):
    store=RatingStore(tmp_path/'league.sqlite3');m=match();populate(store,[m]);d=save_detail(store,m)
    assert d['players'][0]['points']==280 and d['players'][0]['fifty_plus']==2
    reverse=copy.deepcopy(m)
    reverse.update(a='b',b='a',a_name=m['b_name'],b_name=m['a_name'],frame_scores=[0,4])
    flipped=parse_detail(detail_fixture(m),reverse,'source')
    assert flipped['players']==d['players'][::-1] and flipped['frames'][0]['points']==[10,70]
    board=professional_board(store,mode='performance')
    a=next(p for p in board['players'] if p['id']=='a')
    assert a['performance']['coverage']==1 and a['performance']['fifty_plus_per_frame']==.5
    assert a['matches'][0]['performance']['points']==280


@pytest.mark.parametrize('change',['score','name','status','partial','duplicate','points','season','bool'])
def test_invalid_official_details_are_rejected(change):
    m=match();payload=detail_fixture(m);a=payload['data']['attributes']
    if change=='score':a['homePlayerScore']=3
    if change=='name':a['homePlayer']['firstName']='Other'
    if change=='status':a['status']='In Progress'
    if change=='partial':a['history']['matchData']['matchHistory']['frames'].pop()
    if change=='duplicate':a['history']['matchData']['matchHistory']['frames'][1]['frameNumber']=1
    if change=='points':a['history']['matchData']['matchPlayerStatistics']['players'][0]['totalPoints']=0
    if change=='season':a['tournament']['season']=2025
    if change=='bool':a['history']['matchData']['matchHistory']['frames'][0]['homePlayerPoints']=True
    with pytest.raises(ValueError):parse_detail(payload,m,'source')


def test_result_correction_invalidates_cached_detail(tmp_path):
    store=RatingStore(tmp_path/'league.sqlite3');m=match();populate(store,[m]);save_detail(store,m)
    corrected=match(scores=(3,1))
    assert read_details(store,[corrected])=={}


def test_detail_sync_resumes_without_duplicate_requests(tmp_path):
    from types import SimpleNamespace
    store=RatingStore(tmp_path/'league.sqlite3');m=match();populate(store,[m])
    calls=[]
    def get(url,**_):calls.append(url);return json.dumps(detail_fixture(m))
    client=SimpleNamespace(get=get)
    first=sync_details(store,client,limit=1)
    second=sync_details(store,client,limit=1)
    assert first['added']==1 and second['added']==0 and len(calls)==1


def test_season_filter_prevents_future_stats_and_results(tmp_path):
    store=RatingStore(tmp_path/'league.sqlite3');one=match();two=match('m2',day='2025-08-01',season=2025)
    populate(store,[one,two]);save_detail(store,two)
    board=professional_board(store,2024,mode='performance')
    assert board['matches']==1 and board['detail_coverage']['matches']==0
    assert all(p['performance']['covered_matches']==0 for p in board['players'])
