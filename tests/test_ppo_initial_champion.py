"""A new PPO run has a real incumbent before its first scheduled challenge."""
import pytest
import torch

from snooker_ai import train
from snooker_ai.network import CandidateActorCritic,save_checkpoint


class SamplingNotStarted(RuntimeError):
    pass


def arguments(out,*extra):
    return train.parser().parse_args(['--device','cpu','--hidden','32','--layers','1',
        '--stage','full','--best-eval-every','10','--best-eval-frames','40',
        '--out',str(out),*extra])


def stop_before_sampling(monkeypatch):
    def constructor(*args,**kwargs):
        raise SamplingNotStarted('Inspect initial checkpoint without sampling or learning')
    monkeypatch.setattr(train,'ActorPool',constructor)


def test_fresh_ppo_has_initial_champion_before_any_sampling(tmp_path,monkeypatch):
    stop_before_sampling(monkeypatch)
    with pytest.raises(SamplingNotStarted):train.run(arguments(tmp_path))
    baseline=tmp_path/'baselines/update_000000.pt'
    best=tmp_path/'best.pt'
    assert baseline.read_bytes()==best.read_bytes()
    data=torch.load(best,map_location='cpu',weights_only=True)
    assert data['update']==0 and data['total_steps']==0
    assert data['config']['stage']=='full'
    assert not (tmp_path/'latest.pt').exists()


def test_existing_champion_is_preserved_on_fresh_training_initialization(tmp_path,monkeypatch):
    stop_before_sampling(monkeypatch)
    best=tmp_path/'best.pt'
    torch.save({'update':60,'feature_version':3},best)
    before=best.read_bytes()
    with pytest.raises(SamplingNotStarted):train.run(arguments(tmp_path))
    assert best.read_bytes()==before and not (tmp_path/'baselines').exists()


def test_resumed_checkpoint_becomes_baseline_in_new_output(tmp_path,monkeypatch):
    stop_before_sampling(monkeypatch)
    model=CandidateActorCritic(32,1)
    optimizer=torch.optim.Adam(model.parameters())
    source=tmp_path/'source.pt'
    save_checkpoint(source,model,optimizer,600,{'actors':2,'rollout_steps':64},32,
                    extras={'total_steps':76800})
    out=tmp_path/'resumed'
    with pytest.raises(SamplingNotStarted):train.run(arguments(out,'--resume',str(source)))
    assert (out/'best.pt').read_bytes()==source.read_bytes()
    assert not (out/'baselines').exists()


def test_disabled_evaluation_creates_no_champion(tmp_path,monkeypatch):
    stop_before_sampling(monkeypatch)
    with pytest.raises(SamplingNotStarted):
        train.run(arguments(tmp_path,'--best-eval-every','0'))
    assert not (tmp_path/'best.pt').exists() and not (tmp_path/'baselines').exists()
