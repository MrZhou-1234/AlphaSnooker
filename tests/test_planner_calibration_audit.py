import json
import sys
from types import SimpleNamespace as NS

import pytest

from snooker_ai import planner_calibration_audit as audit
from snooker_ai.model import Shot


def test_contact_audit_does_not_vanish_when_final_priority_mask_contains_only_pots():
    pot=NS(shot=Shot(0,1,target_id='red1',pocket_id='rc'))
    defense=NS(shot=Shot(40,.6,target_id='red1',intent='safety'))
    duplicate=NS(shot=defense.shot)
    assert audit.nominees_for_objective([pot],[pot,defense,duplicate],'legal_contact')==[defense]
    assert audit.nominees_for_objective([pot],[pot,defense],'legal_pot')==[pot]


def test_audit_rejects_stale_calibration_before_collecting_blind_outcomes(tmp_path,monkeypatch):
    model=tmp_path/'model.json'
    model.write_text(json.dumps({'implementation_sha256':'old-implementation'}))
    monkeypatch.setattr(sys,'argv',['audit','--model',str(model),'--checkpoint','unused.pt',
        '--config','unused.json','--out',str(tmp_path/'audit')])
    with pytest.raises(ValueError,match='exact calibration implementation'):
        audit.main()
    assert not (tmp_path/'audit/cases').exists()
