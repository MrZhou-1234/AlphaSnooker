"""Resume an existing full-frame training run without replacing its champion."""
from __future__ import annotations

import argparse
import copy
import json
from contextlib import contextmanager
from pathlib import Path

import torch


def prepare_resume(algorithm, run_dir, *, updates=None, overrides=()):
    if algorithm not in ('ppo','double_q'):
        raise ValueError('Choose ppo or double_q')
    run_dir=Path(run_dir).resolve()
    config_path=run_dir/'run_config.json'
    latest,best=run_dir/'latest.pt',run_dir/'best.pt'
    for path in (config_path,latest,best):
        if not path.is_file():
            raise FileNotFoundError(f'Missing original training file: {path}. Select the original directory with --run-dir; no fresh training was started.')
    if algorithm=='ppo':
        from . import train as learner
    else:
        from . import train_q as learner
    parser=learner.parser()
    args=parser.parse_args([])
    saved=json.loads(config_path.read_text(encoding='utf-8'))
    for name in vars(args):
        if name in saved:
            setattr(args,name,copy.deepcopy(saved[name]))
    # Run identity and the requested schedule replace old launch-specific values.
    args.out=str(run_dir)
    args.resume=str(latest)
    args.best_init=str(best)
    args.updates=updates if updates is not None else (1000 if algorithm=='ppo' else 300)
    args.stage=args.best_eval_stage='full'
    args.score_scenarios=0.
    args.checkpoint_every=args.best_eval_every=10
    args.best_eval_frames=40
    args.device=args.best_eval_device='cuda:0'
    if algorithm=='double_q':
        # An earlier migration's reset_replay=True must not clear replay on each restart.
        args.reset_replay=False
    args=parser.parse_args(list(overrides),namespace=args)
    if Path(args.out).resolve()!=run_dir:
        raise ValueError('--out must remain the original run directory. Use --run-dir to select the run; this launcher does not create a new run.')
    if Path(args.resume).resolve()!=latest or Path(args.best_init).resolve()!=best:
        raise ValueError('This continuation launcher uses the selected run/latest.pt and run/best.pt. Select their directory with --run-dir.')
    required={'stage':'full','best_eval_stage':'full','checkpoint_every':10,
              'best_eval_every':10,'best_eval_frames':40,'score_scenarios':0.}
    for key,value in required.items():
        if getattr(args,key)!=value:
            raise ValueError(f'Conflicting --{key.replace("_","-")}: continuation requires {value}')
    checkpoint=torch.load(latest,map_location='cpu',weights_only=True)
    expected='candidate_double_q' if algorithm=='double_q' else 'ppo'
    if checkpoint.get('algorithm','ppo')!=expected:
        raise ValueError(f'Checkpoint algorithm does not match {algorithm}')
    for key in ('update','model','optimizer'):
        if key not in checkpoint:
            raise ValueError(f'Incomplete continuation checkpoint: missing {key}')
    update=int(checkpoint['update'])
    if update<1:
        raise ValueError('Selected checkpoint has not completed an update; select the previous trained run')
    if args.updates<=update:
        raise ValueError(f'Checkpoint is already at update {update}; --updates must be greater than {update}')
    replay=checkpoint.get('replay_state') is not None
    del checkpoint
    champion=torch.load(best,map_location='cpu',weights_only=True)
    if 'model' not in champion or 'update' not in champion:
        raise ValueError('Original best.pt is not a valid champion checkpoint')
    champion_update=int(champion['update'])
    del champion
    details={'algorithm':algorithm,'run_dir':str(run_dir),'resume':str(latest),
        'resume_update':update,'best_path':str(best),'best_update':champion_update,
        'target_update':args.updates,'remaining_updates':args.updates-update,
        'stage':args.stage,'best_eval_stage':args.best_eval_stage,'best_eval_every':10,
        'best_eval_frames':40,'checkpoint_every':10,'actors':args.actors,
        'best_eval_workers':args.best_eval_workers,
        'best_eval_confirm_frames':args.best_eval_confirm_frames,
        'best_eval_confirm_p':args.best_eval_confirm_p,
        'rollout_steps':args.rollout_steps,'record_shots':args.record_shots,
        'replay_available':replay,'reset_replay':getattr(args,'reset_replay',False)}
    return learner,args,details


@contextmanager
def continuation_lock(directory):
    """Prevent two continuation submissions from writing the same run."""
    import os
    with (Path(directory)/'.resume_training.lock').open('a+b') as stream:
        if os.name=='nt':
            import msvcrt
            if stream.seek(0,2)==0:
                stream.write(b'0');stream.flush()
            stream.seek(0)
            try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as error:raise RuntimeError('Another continuation job is using this training directory') from error
        else:
            import fcntl
            try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as error:raise RuntimeError('Another continuation job is using this training directory') from error
        try:yield
        finally:
            if os.name=='nt':
                stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream,fcntl.LOCK_UN)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm',required=True,choices=('ppo','double_q'))
    parser.add_argument('--run-dir',required=True)
    parser.add_argument('--updates',type=int)
    parser.add_argument('--check',action='store_true',help='Read checkpoints and print plan; no sampling, learning or writes')
    options,extra=parser.parse_known_args(argv)
    learner,args,details=prepare_resume(options.algorithm,options.run_dir,updates=options.updates,overrides=extra)
    print(json.dumps({'resume_preflight':details,'check_only':options.check},ensure_ascii=False),flush=True)
    if options.check:
        return details
    with continuation_lock(args.out):
        return learner.run(args)


if __name__=='__main__':
    main()
