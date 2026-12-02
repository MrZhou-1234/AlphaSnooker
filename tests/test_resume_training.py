import json

import pytest
import torch

from snooker_ai.resume_training import main,prepare_resume


def existing_run(tmp_path,algorithm='ppo'):
    root=tmp_path/algorithm;root.mkdir()
    config={'stage':'full','actors':8,'rollout_steps':64 if algorithm=='ppo' else 16,
        'record_shots':True,'hidden':128,'layers':2,'policy_risk_top_k':2,
        'policy_risk_samples':2,'resume':'old_run/emergency.pt','best_init':'old_run/best.pt',
        'out':'old_run','updates':750 if algorithm=='ppo' else 160,'reset_replay':True}
    (root/'run_config.json').write_text(json.dumps(config))
    checkpoint={'algorithm':algorithm if algorithm=='ppo' else 'candidate_double_q',
        'update':680 if algorithm=='ppo' else 110,'model':{'weight':torch.ones(1)},
        'optimizer':{'state':{}},'replay_state':{'sentinel':True} if algorithm!='ppo' else None}
    torch.save(checkpoint,root/'latest.pt')
    torch.save({'update':600 if algorithm=='ppo' else 80,'model':{'weight':torch.zeros(1)}},root/'best.pt')
    return root


@pytest.mark.parametrize('algorithm',['ppo','double_q'])
def test_resume_reuses_existing_output_and_champion_and_preserves_sampling(tmp_path,algorithm):
    root=existing_run(tmp_path,algorithm)
    before={p.name:p.read_bytes() for p in root.iterdir()}
    _,args,info=prepare_resume(algorithm,root)
    assert args.resume==str(root/'latest.pt') and args.out==str(root)
    assert args.best_init==str(root/'best.pt')
    assert args.actors==8 and args.rollout_steps==(64 if algorithm=='ppo' else 16)
    assert args.record_shots and args.policy_risk_samples==2
    assert args.stage==args.best_eval_stage=='full'
    assert args.checkpoint_every==args.best_eval_every==10 and args.best_eval_frames==40
    assert info['resume_update']==(680 if algorithm=='ppo' else 110)
    assert info['best_update']==(600 if algorithm=='ppo' else 80)
    assert {p.name:p.read_bytes() for p in root.iterdir()}==before
    if algorithm=='double_q':assert args.reset_replay is False and info['replay_available']


@pytest.mark.parametrize('missing',['run_config.json','latest.pt','best.pt'])
def test_missing_old_files_fail_without_initializing_another_run(tmp_path,missing):
    root=existing_run(tmp_path);(root/missing).unlink()
    before=set(root.iterdir())
    with pytest.raises(FileNotFoundError):prepare_resume('ppo',root)
    assert set(root.iterdir())==before


def test_new_output_override_is_rejected(tmp_path):
    root=existing_run(tmp_path);other=tmp_path/'new'
    with pytest.raises(ValueError,match='original run directory'):
        prepare_resume('ppo',root,overrides=['--out',str(other)])
    assert not other.exists()


def test_explicit_update_target_is_absolute_and_must_exceed_checkpoint(tmp_path):
    root=existing_run(tmp_path)
    with pytest.raises(ValueError,match='greater than 680'):prepare_resume('ppo',root,updates=680)
    _,args,info=prepare_resume('ppo',root,updates=900)
    assert args.updates==900 and info['remaining_updates']==220


def test_wrong_algorithm_and_conflicting_stage_are_rejected(tmp_path):
    root=existing_run(tmp_path,'double_q')
    with pytest.raises(ValueError,match='algorithm'):prepare_resume('ppo',root)
    with pytest.raises(ValueError,match='Conflicting'):
        prepare_resume('double_q',root,overrides=['--best-eval-stage','one_red'])


def test_check_command_never_calls_training_or_creates_lock(tmp_path,monkeypatch):
    from snooker_ai import train
    root=existing_run(tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('Must not start training')
    monkeypatch.setattr(train,'run',forbidden)
    before={p.name:p.read_bytes() for p in root.iterdir()}
    result=main(['--algorithm','ppo','--run-dir',str(root),'--check'])
    assert result['resume_update']==680
    assert {p.name:p.read_bytes() for p in root.iterdir()}==before
