"""Validate and import local game checkpoints without changing training files."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from uuid import uuid4

MAX_MODEL_BYTES = 256 * 1024 * 1024


def resolve_model_path(path: str | Path) -> str | None:
    text = str(path).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    if not text:
        return None
    resolved = Path(text).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError("找不到模型文件，请填写运行游戏的计算机上的检查点路径，或选择模型文件导入")
    return str(resolved)


def validate_model(path: str | Path) -> str | None:
    resolved = resolve_model_path(path)
    if resolved is None:
        return None
    try:
        import torch

        from .network import Policy

        with torch.random.fork_rng(devices=[]):
            Policy(resolved, "cpu")
    except ImportError as error:
        raise ValueError(
            "当前游戏环境缺少 PyTorch，请在启动游戏使用的 Python 环境安装训练依赖 .[train]"
        ) from error
    except Exception as error:
        raise ValueError(f"模型无法加载，请选择兼容的 Snooker AI 检查点：{error}") from error
    return str(resolved)


def import_model(stream, length: int, filename: str, directory: Path) -> str:
    """Copy a browser-selected checkpoint, validate it, then publish a unique file."""
    if not 0 < length <= MAX_MODEL_BYTES:
        raise ValueError("模型文件必须大于 0 且不超过 256 MB")
    filename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    name = Path(filename)
    if name.suffix.lower() not in (".pt", ".pth"):
        raise ValueError("请选择 .pt / .pth 模型文件")
    stem = re.sub(r"[^\w.-]", "_", name.stem)[:80] or "model"
    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as target:
            temporary = Path(target.name)
            remaining = length
            while remaining:
                block = stream.read(min(1024 * 1024, remaining))
                if not block:
                    raise ValueError("模型上传未完成，请重试")
                target.write(block)
                remaining -= len(block)
        validate_model(temporary)
        destination = directory / f"{stem}_{uuid4().hex[:12]}{name.suffix.lower()}"
        temporary.replace(destination)
        return str(destination.resolve())
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
