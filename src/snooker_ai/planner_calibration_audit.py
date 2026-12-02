"""Independent audit on actual shared-planner nominees, not slowed seed shots."""
from __future__ import annotations
import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict,replace
from multiprocessing import get_context
from pathlib import Path

from . import difficulty_calibration as dc
from . import difficulty_data as data
from . import runtime_calibration as runtime
from .model import State,SearchConfig,load_config
from .phase2_validation_data import build_dataset
from .planner import Planner
from .recording import atomic_json

_POLICY=None


def nominees_for_objective(ranked,generated,objective,limit=2):
    """Sample queried candidates even if the final priority mask is all pots."""
    pool=[c for c in [*ranked,*generated] if (c.shot.pocket_id is not None)==(objective=='legal_pot')]
    nominees=[];seen=set()
    for candidate in pool:
        if candidate.shot not in seen:
            seen.add(candidate.shot);nominees.append(candidate)
        if len(nominees)>=limit:break
    return nominees


def init(checkpoint):
    global _POLICY
    import torch
    from .network import Policy
    torch.set_num_threads(1)
    _POLICY=Policy(checkpoint,'cpu');_POLICY.max_candidates=32


def case_task(task):
    case,domain=task['case'],task['domain']
    table,physics,uncertainty,_=load_config(task['config'])
    state=State.from_dict(case['state'])
    search=replace(load_config(task['config'])[3],seed=task['seed']+int(case['group_id'][:8],16),
        max_candidates=32,population=32,elites=8,cem_iterations=1,robust_top_k=1,
        robust_samples=1,response_depth=0,tree_simulations=0,difficulty_calibration_path=None)
    planner=Planner(table,physics,uncertainty,search)
    generated=[];original=planner.candidates
    def capture(*args,**kwargs):
        result=original(*args,**kwargs);generated.extend(result);return result
    planner.candidates=capture
    choices=planner.policy_candidates(state,32,risk_top_k=2,risk_samples=2,noise=True)
    ranked=_POLICY.rank(state,choices,table,physics)
    rows=[]
    for objective in dc.OBJECTIVES:
        nominees=nominees_for_objective(ranked,generated,objective)
        ranked_ids={id(c) for c in ranked}
        for candidate in nominees:
            shot=candidate.shot;candidate_id=data._hash(asdict(shot))[:24]
            base=dc.nominal_row(case['id'],candidate_id,objective,candidate.tactics['difficulty'],shot,
                               domain,group_id=case['group_id'],route=candidate.tactics['nominal_route'])
            base.update(setup_tags=case['tags'],nominal={'points':candidate.transition.points,
                'foul_points':candidate.transition.foul_points,'first_contacts':list(candidate.outcome.first_contacts)},
                candidate_sampling='ranked_final' if id(candidate) in ranked_ids else 'generated_pre_mask',
                candidate_selected=bool(ranked and candidate is ranked[0]))
            for index in range(task['samples']):
                rows.append({**base,'trial':index,'execution':data._trial(state,shot,table,physics,uncertainty,
                    task['seed'],case['group_id'],index)})
    return case,rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True)
    p.add_argument('--model',required=True);p.add_argument('--config',required=True);p.add_argument('--out',required=True)
    p.add_argument('--workers',type=int,default=12);p.add_argument('--count-per-tag',type=int,default=40)
    p.add_argument('--samples',type=int,default=32);p.add_argument('--seed',type=int,default=2026110919)
    args=p.parse_args();root=Path(args.out);root.mkdir(parents=True,exist_ok=False)
    model_bytes=Path(args.model).read_bytes()
    artifact=json.loads(model_bytes)
    import hashlib
    implementation=hashlib.sha256(Path(runtime.__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    if artifact.get('implementation_sha256')!=implementation:
        raise ValueError('Freeze a model fitted with this exact calibration implementation before auditing')
    # The original model can live outside this run. Pin its exact bytes before
    # collecting any new outcomes so external edits cannot change the evaluated fit.
    (root/'frozen_model.json').write_bytes(model_bytes)
    table,physics,uncertainty,_=load_config(args.config);domain=dc.make_domain(table,physics,uncertainty)
    if artifact.get('physical_signature')!=runtime.physical_signature(domain):
        raise ValueError('Calibration physical/noise domain differs from planner audit')
    dataset=build_dataset(args.count_per_tag,args.seed,table,physics,uncertainty,include_opening=False)
    cases=data.unique_cases(dataset,len(dataset['cases']),table,physics)
    from .selection_identity import candidate_source_identity
    manifest={'domain':domain,'cases':cases,'samples':args.samples,'candidate_source':'shared_planner_PPO690_q_off',
              'candidate_source_identity':candidate_source_identity(),
              'sampling_protocol':'up to two distinct nominees/objective: ranked final first, generated pre-mask fallback; provenance retained per row',
              'checkpoint_sha256':data._file_hash(args.checkpoint),'model_sha256':hashlib.sha256(model_bytes).hexdigest()}
    if set(artifact['development_groups']) & {c['group_id'] for c in cases}:
        raise ValueError('Audit geometry overlaps development; do not silently remove blind cases')
    atomic_json(root/'manifest.json',manifest);atomic_json(root/'domain.json',domain)
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context('spawn'),initializer=init,initargs=(args.checkpoint,)) as pool:
        tasks=[dict(case=c,domain=domain,config=args.config,seed=args.seed,samples=args.samples) for c in cases]
        for future in as_completed([pool.submit(case_task,task) for task in tasks]):
            case,records=future.result();rows.extend(records)
            destination=root/'cases'/f"{case['id']}.jsonl";destination.parent.mkdir(exist_ok=True)
            destination.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records))
            print(json.dumps({'case':case['id'],'records':len(records)}),flush=True)
    (root/'records.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
    records,domain=runtime.read_pool(root)
    report,predictions=runtime.evaluate_blind(artifact,records,domain,bootstrap=1000)
    report['candidate_source']='actual current planner ranked nominees and generated pre-mask fallback; independent states and noise; no refit'
    atomic_json(root/'report.json',report)
    artifact['status']='ready' if report['ready'] else 'not_ready'
    artifact['planner_candidate_validation']={'passed':report['ready'],'report_sha256':hashlib.sha256((root/'report.json').read_bytes()).hexdigest(),
        'candidate_source':report['candidate_source'],'candidate_source_identity':candidate_source_identity(),
        'sampling_protocol':manifest['sampling_protocol']}
    atomic_json(root/'deployment_model.json',artifact)
    (root/'predictions.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in predictions))
    print(json.dumps({'ready':report['ready'],'reasons':report['reasons']}),flush=True)


if __name__=='__main__':main()
