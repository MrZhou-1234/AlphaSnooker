"""Sequential release gates: fixed states -> full A/B -> isolated short training.

This runner never overwrites original checkpoints, runs, or production source.
Failed or inconclusive gates stop progression and leave a resumable status file.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

from .recording import atomic_json


def match_gate(report, *, confirmation):
    reasons=[];frames=report.get('frames',0);completed=report.get('completed',0)
    rate=report.get('paired_a_win_rate');lower=report.get('paired_a_win_rate_lower95')
    foul=report.get('a_b_foul_rates');seconds=report.get('a_b_mean_decision_seconds')
    finite=lambda x:isinstance(x,(int,float)) and math.isfinite(x)
    valid_pair=lambda values: isinstance(values,(list,tuple)) and len(values)==2 and all(finite(x) for x in values)
    if (not all(finite(x) for x in (frames,completed,rate))
            or confirmation and not finite(lower)
            or not valid_pair(foul) or not valid_pair(seconds)
            or not 0<=rate<=1 or not 0<=completed<=frames
            or any(not 0<=x<=1 for x in foul) or any(x<0 for x in seconds)):
        return {'passed':False,'reasons':['invalid_or_nonfinite_match_metrics'],'confirmation':confirmation}
    if frames != (200 if confirmation else 40):reasons.append('wrong_frame_budget')
    if report.get('config',{}).get('stage')!='full':reasons.append('not_full')
    if completed/max(1,frames)<.90:reasons.append('too_many_incomplete_frames')
    if rate is None or rate<.45:reasons.append('score_rate_below_noninferiority_margin')
    if confirmation and (lower is None or lower<.45):reasons.append('paired_noninferiority_unproven')
    if foul[0]>foul[1]+.02:reasons.append('foul_rate_regression')
    if seconds[0]>2*max(1e-6,seconds[1]):reasons.append('decision_time_budget_exceeded')
    return {'passed':not reasons,'reasons':reasons,'confirmation':confirmation,
            'win_score_noninferiority_margin':.05,'paired_score_rate':rate,'paired_lower95':lower}


def verify_fixed_identity(manifest,checkpoint_sha256):
    """Fixed-state evidence must test the same weights and declared protocol."""
    from .robustness import SELECTION_PROTOCOL
    if manifest.get('checkpoint_sha256')!=checkpoint_sha256:
        raise ValueError('Fixed-state evidence belongs to different checkpoint weights')
    if (manifest.get('selection_protocol')!=SELECTION_PROTOCOL or manifest.get('samples',0)<32
            or manifest.get('noise') is not True or manifest.get('candidates')!=32
            or manifest.get('search_iterations')!=1):
        raise ValueError('Fixed-state evidence used an incompatible action or validation protocol')
    config=manifest.get('search_configs',{}).get('screen_only',{})
    if (config.get('escape_risk_screen') is not True or config.get('cushion_rest_seeds') is not False
            or config.get('tree_simulations')!=0 or config.get('difficulty_calibration_path') is not None):
        raise ValueError('Fixed-state evidence changed P1/q/tree scope')


def run(args):
    output=Path(args.out).resolve();output.mkdir(parents=True,exist_ok=True)
    root=Path(args.fixed_root).resolve()
    legacy=Path(__file__).resolve().parents[2]/'baseline'
    if not (legacy/'src/snooker_ai/planner.py').is_file():raise ValueError('Frozen whole-program baseline is required')
    model=Path(args.checkpoint).resolve()
    identity={'checkpoint_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),
        'fixed_root':str(root),'candidates':32,'search_iterations':1,'max_strokes':600,
        'stage':'full','frames_screen':40,'frames_confirmation':200,
        'screen_seed':2026110171,'confirmation_seed':2026110271,'short_updates':20,
        'gate_scope':'P1 screen on vs off; same frozen weights; q disabled; PUCT zero'}
    manifest=output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:raise ValueError('Pipeline identity changed')
    atomic_json(manifest,identity)
    status={'stage':'fixed_state_gate','large_training_started':False,'short_training_started':False,'gates':{}}
    for name in ('fixed_development','fixed_blind'):
        path=root/name/'factorial_report.json'
        if not path.is_file():raise ValueError('Fixed-state acceptance is not complete: '+str(path))
        report=json.loads(path.read_text());status['gates'][name]=report['readiness']
        if not report.get('complete') or not report['training_ready']:
            status.update(stage='blocked_fixed_state_gate',blocked_by=name)
            atomic_json(output/'pipeline_status.json',status);return status
        fixed_manifest=json.loads((root/name/'manifest.json').read_text())
        verify_fixed_identity(fixed_manifest,identity['checkpoint_sha256'])
    # The planner files must be exactly the ones measured by the fixed-state run.
    reference=json.loads((root/'fixed_blind/manifest.json').read_text())['source_sha256']
    from .selection_identity import FILES
    for name in (*FILES,'cueing.py','tactical_planning.py','tactical_routes.py','tactics.py','strategy.py'):
        actual=hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
        if actual!=reference[name]:raise ValueError('Untested shared source changed: '+name)
    for label,frames,seed in (('full_screen40',40,identity['screen_seed']),('full_confirm200',200,identity['confirmation_seed'])):
        target=output/label;report_file=target/'report.json'
        if not report_file.is_file():
            if target.exists() and any(target.iterdir()):raise ValueError('Partial match preserved; resume must not overwrite it: '+str(target))
            command=[sys.executable,'-u','-m','snooker_ai.evaluate','--policy-a',str(model),'--policy-b',str(model),
                '--config',str(root/'configs/baseline_full.json'),'--config-a',str(root/'configs/screen_full.json'),
                '--config-b',str(root/'configs/baseline_full.json'),'--legacy-root-b',str(legacy),'--stage','full','--frames',str(frames),
                '--max-strokes','600','--candidates','32','--search-iterations','1','--policy-risk-top-k','2','--policy-risk-samples','2',
                '--noise','--seed',str(seed),'--workers',str(args.workers),'--device',args.device,'--no-register-rating','--out',str(target)]
            subprocess.run(command,check=True)
        report=json.loads(report_file.read_text());gate=match_gate(report,confirmation=frames==200)
        status['gates'][label]=gate
        if not gate['passed']:
            status.update(stage='blocked_match_gate',blocked_by=label)
            atomic_json(output/'pipeline_status.json',status);return status
    import torch
    checkpoint=torch.load(model,map_location='cpu',weights_only=True)
    target_update=int(checkpoint['update'])+20
    target=output/'short_ppo'
    status.update(stage='short_ppo',short_training_started=True,short_target_update=target_update)
    atomic_json(output/'pipeline_status.json',status)
    latest=target/'latest.pt'
    resume=latest if latest.is_file() else model
    command=[sys.executable,'-u','-m','snooker_ai.train','--device',args.device,'--resume',str(resume),
        '--best-init',str(model),'--config',str(root/'configs/screen_full.json'),'--stage','full','--score-scenarios','0',
        '--updates',str(target_update),'--hidden',str(checkpoint['architecture']['hidden']),'--layers',str(checkpoint['architecture']['layers']),
        '--actors',str(args.workers),'--rollout-steps','64','--epochs','4','--minibatch','128',
        '--candidates','32','--search-iterations','1','--policy-risk-top-k','2','--policy-risk-samples','2',
        '--best-eval-every','10','--best-eval-frames','40','--best-eval-stage','full','--best-eval-device',args.device,
        '--best-eval-workers',str(args.workers),'--checkpoint-every','10','--max-strokes','600','--out',str(target)]
    subprocess.run(command,check=True)
    status.update(stage='short_training_complete_requires_independent_review')
    atomic_json(output/'pipeline_status.json',status);return status


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fixed-root',required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--workers',type=int,default=8)
    print(json.dumps(run(p.parse_args()),indent=2),flush=True)


if __name__=='__main__':main()
