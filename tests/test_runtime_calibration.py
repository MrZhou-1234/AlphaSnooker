import copy
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from snooker_ai import difficulty_calibration as dc
from snooker_ai import runtime_calibration as rc
from snooker_ai.model import Ball, PhysicsConfig, Shot, State, TableConfig, UncertaintyConfig
from snooker_ai.shot_difficulty import estimate_shot_difficulty


def fixture():
    table,physics=TableConfig(),PhysicsConfig()
    state=State((Ball('cue','white',.8,1),Ball('red1','red',1,1.5)))
    shot=Shot(70,1,target_id='red1',pocket_id='rc',intent='attack')
    domain=dc.make_domain(table,physics,UncertaintyConfig())
    difficulty=estimate_shot_difficulty(state,shot,table,physics)
    row=dc.nominal_row('c','a','legal_pot',difficulty,shot,domain)
    row.update(runtime_context=rc.context(state,shot,table,physics,{'points':1,'foul_points':0,'first_contacts':['red1']}),
               execution={'points':1,'foul_points':0,'first_contacts':['red1'],'simulation_error':False},trial=0)
    return row,domain


def test_runtime_vector_ignores_setup_tags_and_execution_labels():
    row,_=fixture();expected=rc.vector(row)
    row['setup_tags']=['full','underhit'];row['execution']={'simulation_error':True}
    np.testing.assert_array_equal(expected,rc.vector(row))
    assert len(expected)==len(rc.FEATURE_NAMES)


def test_context_changes_for_real_crowded_state_without_dataset_tags():
    row,_=fixture();assert rc.regime(row)=='open'
    row['runtime_context']['red_count']=1
    assert rc.regime(row)=='crowded'


def test_blind_rejects_geometry_seen_during_development():
    row,domain=fixture()
    with pytest.raises(ValueError,match='overlaps'):
        rc.evaluate_blind({'physical_signature':rc.physical_signature(domain),'development_groups':['c']},[row],domain)


def test_physically_changed_domain_does_not_reuse_model():
    _,domain=fixture();shift=copy.deepcopy(domain);shift['physics']['rolling_friction']*=2
    assert rc.physical_signature(domain)!=rc.physical_signature(shift)
    # Changing development source metadata is allowed, physical label provenance is not.
    shift=copy.deepcopy(domain);shift['code_hashes']['planner.py']='different candidate selection'
    assert rc.physical_signature(domain)==rc.physical_signature(shift)


def test_frozen_unvalidated_model_cannot_return_runtime_probability():
    row,domain=fixture()
    assert rc.probability({'schema_version':rc.SCHEMA,'status':'frozen_not_blind_validated'},row,domain) is None


def test_seed_validation_alone_cannot_qualify_real_planner_predictions():
    row,domain=fixture()
    assert rc.probability({'schema_version':rc.SCHEMA,'status':'ready'},row,domain) is None
    assert rc.probability({'schema_version':rc.SCHEMA,'status':'ready',
                          'planner_candidate_validation':{'passed':False}},row,domain) is None


def test_ece_distinguishes_calibration_from_absolute_prediction_error():
    labels=np.array([0.,1.]*40);predictions=np.full(80,.5);groups=np.array([str(i//2) for i in range(80)])
    result=dc._metrics(labels,predictions,groups)
    assert result['ece']==pytest.approx(0)
    assert result['brier']==pytest.approx(.25)


def test_group_sufficient_statistics_match_existing_trial_bootstrap():
    rng=np.random.default_rng(7)
    groups=np.array([str(i) for i in range(13) for _ in range(1+i)])
    y=rng.integers(2,size=len(groups)).astype(float);prediction=rng.uniform(.01,.99,size=len(groups))
    old=dc._assessment(y,prediction,groups,.4,200,41)
    new=rc.grouped_assessment(y,prediction,groups,.4,200,41)
    for key in ('brier_improvement','brier_improvement_case_bootstrap95','ece_case_bootstrap95'):
        np.testing.assert_allclose(old[key],new[key],atol=1e-12)
    assert old['model']['ece']==pytest.approx(new['model']['ece'])


def test_forest_json_round_trip_preserves_inference():
    row,_=fixture();rows=[]
    for i in range(50):
        r=copy.deepcopy(row);r['group_id']=str(i);r['case_id']=str(i)
        r['shot']['cue_speed_mps']=.2+i/20
        r['execution']['points']=int(i%3!=0)
        rows.append(r)
    model=rc.fit_model(rows,'forest_6')
    import json
    copied=json.loads(json.dumps(model))
    values=np.stack([rc.vector(r) for r in rows])
    np.testing.assert_allclose(rc.raw(model,values),rc.raw(copied,values),atol=1e-12)


def test_legacy_bank_intent_does_not_change_same_physical_calibration_input():
    row,_=fixture()
    row['route']={'target_cushion_before_pot':True,'target_cushion_count':1,'target_jaw_before_pot':True}
    expected=rc.vector(row)
    row['shot']['intent']='bank'
    np.testing.assert_array_equal(expected,rc.vector(row))
    # A declared bank with no observed cushion also has a physical invariant.
    row['route']={};expected=rc.vector(row)
    row['shot']['intent']='attack'
    np.testing.assert_array_equal(expected,rc.vector(row))


def test_abstaining_required_tag_is_reported_but_cannot_pass_complete_gate(monkeypatch):
    row,domain=fixture();row['setup_tags']=['full']
    rows=[]
    for i in range(40):
        r=copy.deepcopy(row);r['case_id']=r['group_id']=f'blind-{i}'
        r['execution']['points']=i%2;rows.append(r)
    monkeypatch.setattr(rc,'infer',lambda *a,**kw:(.5,False))
    artifact={'physical_signature':rc.physical_signature(domain),'development_groups':[],
        'models':{'legal_pot':{'constant':.5}},
        'gates':{'min_cases_per_stratum':30,'max_ece':.1,'max_ece_upper95':.15,'min_support_coverage':.95}}
    report,predictions=rc.evaluate_blind(artifact,rows,domain,bootstrap=200)
    full=report['reports']['legal_pot']['full']
    assert not report['ready']
    assert full['status']=='unsupported_scope' and full['none_count']==40
    assert 'coverage_below_gate' in full['reasons']
    assert any(reason.startswith('legal_pot/full:') for reason in report['reasons'])
    assert all(p['probability'] is None for p in predictions)


def test_changed_planner_cannot_reuse_previous_runtime_qualification():
    row,domain=fixture()
    import hashlib
    from pathlib import Path
    artifact={'schema_version':rc.SCHEMA,'status':'ready',
        'feature_names':list(rc.FEATURE_NAMES),'physical_signature':rc.physical_signature(domain),
        'implementation_sha256':hashlib.sha256(Path(rc.__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
        'planner_candidate_validation':{'passed':True,'candidate_source_identity':{'planner.py':'old-source'}}}
    assert rc.probability(artifact,row,domain) is None
