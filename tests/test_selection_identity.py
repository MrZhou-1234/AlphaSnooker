from snooker_ai.selection_identity import FILES,candidate_source_identity,replay_source_identity


def test_tactical_and_reward_edits_cannot_silently_reuse_old_replay(tmp_path):
    for name in (*FILES,'environment.py'):
        (tmp_path/name).write_bytes(b'original\n')
    before=candidate_source_identity(tmp_path)
    (tmp_path/'tactical_routes.py').write_bytes(b'changed route proposals\n')
    assert candidate_source_identity(tmp_path)!=before
    before=replay_source_identity(tmp_path)
    (tmp_path/'environment.py').write_bytes(b'changed reward or termination\n')
    assert replay_source_identity(tmp_path)!=before
