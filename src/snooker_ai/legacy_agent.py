"""Process-isolated frozen baseline: never mix old and new Python packages."""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

WORKER = r'''
import json,sys
from dataclasses import asdict,fields
import torch
from snooker_ai.model import TableConfig,UncertaintyConfig,SearchConfig,State,physics_from_dict
from snooker_ai.network import Policy
from snooker_ai.planner import Planner
torch.set_num_threads(1)
planner=policy=None
for line in sys.stdin:
    request=json.loads(line)
    if request['command']=='setup':
        table=TableConfig(**request['table']);physics=physics_from_dict(request['physics'])
        uncertainty=UncertaintyConfig(**{k:v for k,v in request['uncertainty'].items() if k in {f.name for f in fields(UncertaintyConfig)}});allowed={field.name for field in fields(SearchConfig)}
        search=SearchConfig(**{key:value for key,value in request['search'].items() if key in allowed})
        planner=Planner(table,physics,uncertainty,search)
        key=(request['checkpoint'],request['device'])
        if policy is None or key!=loaded:
            policy=Policy(*key);loaded=key
        print(json.dumps({'ready':True}),flush=True)
    elif request['command']=='step':
        state=State.from_dict({k:v for k,v in request['state'].items() if k in {f.name for f in fields(State)}})
        candidates=planner.policy_candidates(state,request['limit'],risk_top_k=request['risk_top_k'],risk_samples=request['risk_samples'],noise=request['noise'])
        chosen=policy.rank(state,candidates,planner.table,planner.physics)[0]
        print(json.dumps({'shot':asdict(chosen.shot),'tactics':chosen.tactics,'nominal_points':chosen.transition.points,'diagnostics':planner.last_candidate_diagnostics}),flush=True)
'''


class Backend:
    def __init__(self, root):
        root=Path(root).resolve()
        if not (root/'src/snooker_ai/planner.py').is_file():
            raise ValueError('Frozen legacy package missing')
        env=dict(os.environ,PYTHONPATH=str(root/'src'),PYTHONDONTWRITEBYTECODE='1')
        self.errors=tempfile.TemporaryFile()
        self.process=subprocess.Popen([sys.executable,'-u','-c',WORKER],cwd=root,env=env,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.errors,text=True,bufsize=1)
        atexit.register(self.close)

    def call(self, payload):
        try:
            self.process.stdin.write(json.dumps(payload,allow_nan=False)+'\n');self.process.stdin.flush()
            line=self.process.stdout.readline()
            if not line:raise RuntimeError('Frozen baseline process stopped')
            return json.loads(line)
        except (BrokenPipeError,ValueError,RuntimeError) as error:
            self.errors.seek(0)
            raise RuntimeError(str(error)+'\n'+self.errors.read().decode(errors='replace')[-3000:]) from error

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        self.errors.close()


class LegacyPlanner:
    externally_selected=True

    def __init__(self, backend, table, physics, uncertainty, search, checkpoint, device):
        self.backend=backend
        backend.call(dict(command='setup',table=asdict(table),physics=asdict(physics),
            uncertainty=asdict(uncertainty),search=asdict(search),checkpoint=checkpoint,device=device))
        self.last_candidate_diagnostics={}

    def policy_candidates(self,state,limit,*,risk_top_k,risk_samples,noise):
        from .model import Shot
        result=self.backend.call(dict(command='step',state=state.to_dict(),limit=limit,
                                     risk_top_k=risk_top_k,risk_samples=risk_samples,noise=noise))
        self.last_candidate_diagnostics=result['diagnostics']
        return [SimpleNamespace(shot=Shot(**result['shot']),tactics=result['tactics'],
                                transition=SimpleNamespace(points=result['nominal_points']))]
