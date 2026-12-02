import pytest
from snooker_ai.phase2_acceptance import match_gate


def report():
    return dict(frames=200,completed=200,config={'stage':'full'},paired_a_win_rate=.57,
                paired_a_win_rate_lower95=.49,a_b_foul_rates=[.01,.03],a_b_mean_decision_seconds=[1.5,1.])


def test_confirmation_requires_statistical_noninferiority():
    r=report();assert match_gate(r,confirmation=True)['passed']
    r['paired_a_win_rate_lower95']=.4
    assert 'paired_noninferiority_unproven' in match_gate(r,confirmation=True)['reasons']


@pytest.mark.parametrize('field,value',[('paired_a_win_rate',float('nan')),
    ('paired_a_win_rate_lower95',float('nan')),('a_b_foul_rates',[float('nan'),.01]),
    ('a_b_mean_decision_seconds',[1,float('inf')]),('completed',201)])
def test_corrupted_or_nonfinite_evidence_cannot_release_training(field,value):
    r=report();r[field]=value
    assert not match_gate(r,confirmation=True)['passed']


def test_fixed_state_acceptance_is_bound_to_tested_checkpoint():
    from snooker_ai.phase2_acceptance import verify_fixed_identity
    from snooker_ai.robustness import SELECTION_PROTOCOL
    manifest={'checkpoint_sha256':'tested','selection_protocol':SELECTION_PROTOCOL,'samples':32,
        'noise':True,'candidates':32,'search_iterations':1,'search_configs':{'screen_only':{
            'escape_risk_screen':True,'cushion_rest_seeds':False,'tree_simulations':0,'difficulty_calibration_path':None}}}
    verify_fixed_identity(manifest,'tested')
    with pytest.raises(ValueError,match='different checkpoint'):
        verify_fixed_identity(manifest,'other-weights')
    manifest['search_configs']['screen_only']['difficulty_calibration_path']='unvalidated.json'
    with pytest.raises(ValueError,match='scope'):
        verify_fixed_identity(manifest,'tested')


@pytest.mark.parametrize('change',[{'completed':100},{'config':{'stage':'one_red'}},
                                   {'a_b_foul_rates':[.1,.01]},{'a_b_mean_decision_seconds':[4.,1.]}])
def test_result_cannot_advance_on_wrong_protocol_or_regression(change):
    r=report();r.update(change);assert not match_gate(r,confirmation=True)['passed']


def test_side_search_settings_follow_identity_when_seats_swap(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace as NS
    from dataclasses import replace
    from snooker_ai import evaluate
    from snooker_ai.model import Ball,State
    config_a=tmp_path/'a.json';config_b=tmp_path/'b.json'
    config_a.write_text(json.dumps({'search':{'escape_risk_screen':True}}))
    config_b.write_text(json.dumps({'search':{'escape_risk_screen':False}}))
    observed=[]
    class Planner:
        def __init__(self,t,p,u,s):observed.append(s.escape_risk_screen)
    monkeypatch.setattr(evaluate,'Planner',Planner)
    terminal=State((Ball('cue','white',.8,1.),),phase='finished',winner=0)
    monkeypatch.setattr(evaluate,'curriculum_state',lambda *a:terminal)
    args=NS(config=None,config_a=str(config_a),config_b=str(config_b),device='cpu',candidates=8,frozen={})
    evaluate._init_worker(vars(args))
    for frame in (0,1):
        evaluate._play_frame(dict(frame=frame,seed=1,stage='full',ruleset='standard',record_states=False,
            noise=False,candidates=8,search_iterations=0,directed_safety=True,simple_attack_priority=True,
            policy_a='heuristic',policy_b='heuristic',max_strokes=2))
    assert observed==[True,False,False,True]
