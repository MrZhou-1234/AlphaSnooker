from pathlib import Path
import json,sys

from snooker_ai.model import load_config
from snooker_ai.scenarios import fixed_curriculum_start
from snooker_ai.execution_units import launch_speed
from snooker_ai.model import Shot

root=Path.cwd()
table,physics,uncertainty,search=load_config(root/'configs/tactical_training.json')
assert uncertainty.fixed_world and uncertainty.execution_model=='physical_units_v1'
assert uncertainty.aim_max_arcmin==1 and search.fixed_match_layout
states={}
for stage,count in (('one_red',1),('six_red',6),('full',15)):
 state=fixed_curriculum_start(stage,table,physics)
 state.validate(table,physics)
 assert len(state.reds)==count
 states[stage]=state.to_dict()
assert launch_speed(Shot(0,1.),physics)>0
print(json.dumps(dict(v5_launch_preflight='passed',python=sys.executable,
                      fixed_world=True,aim_bound_arcmin=1,stage_ball_counts={k:len(v['balls']) for k,v in states.items()})),flush=True)
