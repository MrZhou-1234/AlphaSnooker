"""Regression evidence for actual-action identity and pre-policy safety masks."""
import copy
from dataclasses import asdict, replace
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from snooker_ai import candidate_risk as risk
from snooker_ai.coverage_matrix import tag_gate
from snooker_ai.model import Ball, PhysicsConfig, SearchConfig, Shot, State, TableConfig, UncertaintyConfig
from snooker_ai.phase2_validation import verify_saved_case
from snooker_ai.robustness import SELECTION_PROTOCOL, action_identity, select_action


def test_shared_screen_checks_even_unflagged_actions_before_sampling(monkeypatch):
    def candidate(name, intent):
        return NS(shot=NS(name=name, intent=intent, decision=None, target_id='red1', pocket_id=None), value=1, tactics={})
    bad, good = candidate('bad','safety'), candidate('good','attack')
    calls=[]
    def assess(state, shot, *a, **kw):
        calls.append(shot.name)
        return risk.summarize_attempts([{'legal': shot.name=='good', 'foul':shot.name=='bad'}]*kw.get('samples',8))
    monkeypatch.setattr(risk,'assess_candidate',assess)
    slate, _=risk.screen_escape_candidates([bad,good],None,None,None,None,samples=8,all_actions=True)
    assert set(calls)=={'bad','good'}
    assert slate==[good]
    assert bad not in slate  # cannot be an encoded PPO/DQN action


def test_underhit_cannot_pass_by_avoiding_attack():
    result=tag_gate('underhit',{'score':0,'legal_any':1,'foul':0,'simulation_error':0})
    assert not result['passed'] and any('score' in s for s in result['reasons'])


def test_resume_rejects_validation_bound_to_a_different_shot():
    search=SearchConfig()
    state=State((Ball('cue','white',.8,.8),Ball('red1','red',1.1,1.5)))
    case={'id':'x','state':state.to_dict()}
    shot=Shot(90,1,target_id='red1')
    saved=dict(case_id='x',case_index=0,variant='screen_only',state=case['state'],
               phase2_flags={'cushion_rest_seeds':False,'escape_risk_screen':True},
               search_config=asdict(search),selected={'shot':asdict(shot)},
               selection_protocol=SELECTION_PROTOCOL,selected_action_sha256=action_identity(shot),
               validation_action_sha256=action_identity(shot),validation={'samples':32})
    verify_saved_case(saved,case,0,'screen_only',search,32)
    saved['selected']['shot']['cue_speed_mps']=.1
    with pytest.raises(ValueError,match='binding'):
        verify_saved_case(saved,case,0,'screen_only',search,32)


@pytest.mark.integration
@pytest.mark.parametrize('algorithm',['ppo','candidate_double_q'])
def test_both_networks_select_the_same_recorded_and_executed_action(algorithm):
    import torch
    from snooker_ai.network import CandidateActorCritic, CandidateQNetwork
    from snooker_ai.planner import Planner
    torch.set_num_threads(1);torch.manual_seed(4)
    model=(CandidateActorCritic if algorithm=='ppo' else CandidateQNetwork)(32,1).eval()
    policy=NS(model=model,device='cpu')
    state=State((Ball('cue','white',.8,1.7845),Ball('red1','red',1.3,1.7845)))
    search=SearchConfig(seed=77,max_candidates=8,population=8,elites=2,cem_iterations=0,
                        skill_budget=0,tactical_trials=0,tactical_top_k=0,reply_probe_budget=0,
                        continuation_top_k=1,continuation_candidates=1,continuation_depth=1,
                        continuation_width=1,cushion_rest_seeds=False,escape_risk_screen=True,
                        escape_risk_samples=8,escape_risk_top_k=64)
    chosen, row=select_action(Planner,policy,state,TableConfig(),PhysicsConfig(),UncertaintyConfig(),search,2,2,True)
    assert row['selected']['shot']==asdict(chosen.shot)
    assert row['selected_action_sha256']==action_identity(chosen.shot)
    index=row['actor']['selected_index']
    assert row['final_candidates'][index]['shot']==asdict(chosen.shot)
    assert sum(c['selected'] for c in row['final_candidates'])==1
    assert row['selection_simulation_calls'].get('execution',0)>=8



def test_one_bad_trial_is_not_proof_a_good_attack_must_be_deleted(monkeypatch):
    c=NS(shot=NS(intent='attack',decision=None,target_id='red1',pocket_id='rc'),transition=NS(points=1),value=1,tactics={})
    observed=risk.summarize_attempts([{'legal':True,'score':True}]*7+[{'foul':True}])
    monkeypatch.setattr(risk,'assess_candidate',lambda *a,**kw:dict(observed))
    slate,_=risk.screen_escape_candidates([c],None,None,None,None,samples=8,all_actions=True)
    assert slate==[c]
    assert not c.tactics['execution_screen']['observed_threshold_met']
    assert c.tactics['execution_screen']['decision']=='retained_observed'


def test_defensive_contact_does_not_inherit_attack_uncertainty_exemption(monkeypatch):
    bad=NS(shot=NS(intent='escape',decision=None,target_id='red1',pocket_id=None),transition=NS(points=0),value=1,tactics={})
    good=NS(shot=NS(intent='safety',decision=None,target_id='red1',pocket_id=None),transition=NS(points=0),value=0,tactics={})
    def assess(state,shot,*args,**kwargs):
        return risk.summarize_attempts([{'legal':True}]*7+[{'foul':True}]) if shot is bad.shot else risk.summarize_attempts([{'legal':True}]*kwargs.get('samples',8))
    monkeypatch.setattr(risk,'assess_candidate',assess)
    slate,_=risk.screen_escape_candidates([bad,good],None,None,None,None,samples=8,all_actions=True)
    assert slate==[good]


def test_prepolicy_contact_confirmation_is_bounded_and_masks_unverified(monkeypatch):
    candidates=[NS(shot=NS(intent='safety',decision=None,target_id='red1',pocket_id=None),transition=NS(points=0),value=10-i,tactics={}) for i in range(10)]
    samples=[]
    def assess(*args,**kw):
        samples.append(kw['samples'])
        return risk.summarize_attempts([{'legal':True}]*kw['samples'])
    monkeypatch.setattr(risk,'assess_candidate',assess)
    slate,_=risk.screen_escape_candidates(candidates,None,None,None,None,samples=8,top_k=64,all_actions=True)
    assert len(slate)==4
    assert samples.count(32)==4 and samples.count(8)==10
    assert all(c.tactics['execution_screen']['simulations_performed']==40 for c in slate)


@pytest.mark.parametrize('confirmed_score,rail,should_prefer',[(1.,False,True),(.5,False,False),(1.,True,False)])
def test_simple_pot_priority_requires_independent_evidence_and_preserves_legacy_label(monkeypatch,confirmed_score,rail,should_prefer):
    from snooker_ai.attack_priority import policy_simple_attacks
    state=State((Ball('cue','white',.8,1.7845),Ball('red1','red',1.3,1.7845)))
    after=replace(state,phase='finished',winner=0)
    attack=NS(shot=Shot(0,.8,target_id='red1',pocket_id='rc',intent='bank'),transition=NS(points=1,foul_points=0,state=after),value=2,
              tactics={'nominal_route':{'target_potted':True,'target_jaw_before_pot':not rail,'target_rail_before_pot':rail},
                       'difficulty':{'features':{'cue_distance_m':.5,'object_distance_m':.5,'cut_angle_deg':0}}})
    defense=NS(shot=Shot(0,.3,target_id='red1',intent='safety'),transition=NS(points=0,foul_points=0,state=state),value=1,tactics={})
    def assess(*args,**kwargs):
        n=kwargs['samples'];count=n if n==8 else round(n*confirmed_score)
        return risk.summarize_attempts([{'legal':True,'score':True}]*count+[{'legal':True} for _ in range(n-count)])
    monkeypatch.setattr(risk,'assess_candidate',assess)
    slate,_=risk.screen_escape_candidates([attack,defense],state,None,None,None,samples=8,all_actions=True)
    preferred=policy_simple_attacks(slate,state,PhysicsConfig(),True)
    assert (preferred==[attack]) is should_prefer
    assert attack.shot.intent=='bank'  # old checkpoint's categorical input stays stable


def test_failed_independent_confirmation_cannot_be_bypassed_by_a_duplicate_control(monkeypatch):
    state=State((Ball('cue','white',.8,1.7845),Ball('red1','red',1.3,1.7845)))
    after=replace(state,phase='finished',winner=0)
    def attack(technique):
        return NS(shot=Shot(0,.8,target_id='red1',pocket_id='rc',intent='bank',technique=technique),
            transition=NS(points=1,foul_points=0,state=after),value=2,
            tactics={'nominal_route':{'target_potted':True,'target_jaw_before_pot':True,'target_rail_before_pot':False},
                     'difficulty':{'features':{'cue_distance_m':.5,'object_distance_m':.5,'cut_angle_deg':0}}})
    first,duplicate=attack(''),attack('stun')
    defense=NS(shot=Shot(0,.3,target_id='red1',intent='safety'),transition=NS(points=0,foul_points=0,state=state),value=1,tactics={})
    confirmations=[]
    def assess(state,shot,*args,**kwargs):
        n=kwargs['samples']
        bad=n==32 and shot.pocket_id is not None
        if bad:confirmations.append(shot)
        return risk.summarize_attempts([{'legal':not bad,'foul':bad,'score':not bad}]*n)
    monkeypatch.setattr(risk,'assess_candidate',assess)
    slate,_=risk.screen_escape_candidates([first,duplicate,defense],state,None,None,None,samples=8,all_actions=True)
    assert slate==[defense]
    assert len(confirmations)==1
    assert first.tactics['execution_screen']['decision']=='rejected_observed'
    assert duplicate.tactics['execution_screen']['decision']=='rejected_observed'


def test_validation_records_recovered_final_action_without_changing_actor_index(monkeypatch):
    from snooker_ai import robustness
    def candidate(speed):
        return NS(shot=Shot(0,speed,target_id='red1',intent='escape'),value=1,tactics={},
                  transition=NS(points=0,foul_points=0),outcome=NS(events=[]))
    initial,recovered=candidate(.2),candidate(.65)
    class RecoveryPlanner:
        def __init__(self,*args):self.last_candidate_diagnostics={}
        def candidates(self,*args,**kwargs):return [initial]
        def policy_candidates(self,state,*args,**kwargs):
            self.candidates(state)
            return [recovered]
    monkeypatch.setattr(robustness,'actor_diagnostics',lambda *a,**kw:{'selected_index':0})
    state=State((Ball('cue','white',.8,1),Ball('red1','red',1,1.5)))
    chosen,record=select_action(RecoveryPlanner,None,state,TableConfig(),PhysicsConfig(),UncertaintyConfig(),SearchConfig(),2,2,True)
    assert chosen is recovered
    assert record['actor']['selected_index']==record['selected']['final_index']==0
    assert record['selected']['source_stage']=='shared_recovery'
    assert record['selected']['shot']==asdict(recovered.shot)
    assert record['generated_candidates'][record['selected']['source_index']]['shot']==asdict(recovered.shot)
