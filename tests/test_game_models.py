import io
from pathlib import Path

import pytest
import torch

from snooker_ai.game_models import import_model, validate_model
from snooker_ai.network import CandidateActorCritic, save_checkpoint


@pytest.fixture
def checkpoint(tmp_path):
    model = CandidateActorCritic(hidden=32, layers=1)
    file = tmp_path / "模型 best.pt"
    save_checkpoint(file, model, torch.optim.Adam(model.parameters()), 500, {}, 8)
    return file


def test_game_accepts_quoted_path_and_validates_before_replacing(checkpoint):
    from snooker_ai.game_server import GameController

    game = GameController(layout="attack")
    try:
        selected = game.command("model", {"path": f'  "{checkpoint}"  '})
        assert selected["checkpoint"] == str(checkpoint.resolve())
        with pytest.raises(ValueError, match="找不到"):
            game.command("model", {"path": str(checkpoint.parent / "missing.pt")})
        assert game.checkpoint == str(checkpoint.resolve())
        invalid = checkpoint.parent / "bad.pt"
        invalid.write_text("not a model")
        with pytest.raises(ValueError, match="模型无法加载"):
            game.command("model", {"path": str(invalid)})
        assert game.checkpoint == str(checkpoint.resolve())
        assert game.command("model", {"path": ""})["checkpoint"] is None
    finally:
        game.close()


def test_upload_imports_file_content_not_browser_fakepath(checkpoint, tmp_path):
    data = checkpoint.read_bytes()
    dest = tmp_path / "imported"
    saved = Path(import_model(io.BytesIO(data), len(data), r"C:\fakepath\best.pt", dest))
    assert saved.parent == dest and saved.read_bytes() == data
    assert validate_model(saved) == str(saved)
    again = Path(import_model(io.BytesIO(data), len(data), "../../best.pt", dest))
    assert again != saved and again.parent == dest
    assert not list(dest.glob("*.tmp"))


@pytest.mark.parametrize("data,length,name", [(b"bad", 3, "bad.pt"), (b"", 2, "x.pt"),
                                               (b"x", 1, "x.exe"), (b"x", 0, "x.pt")])
def test_rejected_upload_does_not_leave_partial_models(tmp_path, data, length, name):
    with pytest.raises(ValueError):
        import_model(io.BytesIO(data), length, name, tmp_path)
    assert not list(tmp_path.iterdir())
