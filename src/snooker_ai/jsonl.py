"""Crash-safe JSONL append and repair helpers.

A plain ``open(path, "a").write(json + "\\n")`` can leave a half line (or two
objects on one line) if the process is killed between the payload write and
the newline write.  Training checkpoints are written atomically elsewhere;
the metric/history streams must be atomic too, because they are the only
record of which update and which code version produced a result.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

_BACKUP_SUFFIX = ".bak-"


def append_jsonl(path, record) -> None:
    """Append one JSON object using a single locked, fsynced write."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    if os.name == "nt":
        # Windows cannot lock a byte range of an empty file.  Lock a sidecar
        # file instead, so the JSONL stream itself never gets a padding byte.
        lock_path = target.with_name(target.name + ".lock")
        lock = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if os.fstat(lock).st_size == 0:
                os.write(lock, b"0")
                os.fsync(lock)
            os.lseek(lock, 0, os.SEEK_SET)
            import msvcrt

            msvcrt.locking(lock, msvcrt.LK_LOCK, 1)
            try:
                _append_bytes(target, payload)
            finally:
                os.lseek(lock, 0, os.SEEK_SET)
                msvcrt.locking(lock, msvcrt.LK_UNLCK, 1)
        finally:
            os.close(lock)
        return
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_EX)
        try:
            # One write call per record.  O_APPEND keeps concurrent writers
            # from overwriting each other's bytes on POSIX filesystems.
            written = os.write(descriptor, payload)
            if written != len(payload):
                raise OSError(f"Short JSONL write to {target}: {written}/{len(payload)}")
            os.fsync(descriptor)
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def _append_bytes(target: Path, payload: bytes) -> None:
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        written = os.write(descriptor, payload)
        if written != len(payload):
            raise OSError(f"Short JSONL write to {target}: {written}/{len(payload)}")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def iter_objects(line: str):
    """Yield every JSON object embedded in one line (repairs concatenation)."""
    decoder = json.JSONDecoder()
    position = 0
    length = len(line)
    while position < length:
        while position < length and line[position].isspace():
            position += 1
        if position >= length:
            return
        value, position = decoder.raw_decode(line, position)
        yield value


def inspect_file(path) -> dict:
    """Return line/object counts and the first malformed line, without writing."""
    target = Path(path)
    total = objects = malformed = 0
    first_bad = None
    if not target.is_file():
        return {"path": str(target), "exists": False, "lines": 0, "objects": 0,
                "malformed": 0, "first_bad": None}
    for number, line in enumerate(target.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        total += 1
        try:
            json.loads(line)
            objects += 1
        except json.JSONDecodeError as error:
            malformed += 1
            if first_bad is None:
                first_bad = {"line": number, "error": str(error), "length": len(line)}
    return {"path": str(target), "exists": True, "lines": total, "objects": objects,
            "malformed": malformed, "first_bad": first_bad}


def repair_file(path, *, apply: bool = False) -> dict:
    """Split concatenated objects into one-per-line and drop empty partial lines."""
    target = Path(path)
    if not target.is_file():
        return {"path": str(target), "changed": False, "reason": "missing"}
    original = target.read_text(encoding="utf-8")
    repaired_lines = []
    split = dropped = 0
    for line in original.splitlines():
        if not line.strip():
            continue
        try:
            json.loads(line)
            repaired_lines.append(line)
            continue
        except json.JSONDecodeError:
            pass
        try:
            values = list(iter_objects(line))
        except json.JSONDecodeError:
            dropped += 1
            continue
        if len(values) <= 1:
            dropped += 1
            continue
        split += len(values) - 1
        repaired_lines.extend(json.dumps(value, ensure_ascii=False) for value in values)
    repaired = "\n".join(repaired_lines) + ("\n" if repaired_lines else "")
    changed = repaired != original
    report = {"path": str(target), "changed": changed, "split_objects": split,
              "dropped_lines": dropped, "lines_before": len(original.splitlines()),
              "lines_after": len(repaired_lines)}
    if apply and changed:
        backup = target.with_name(target.name + _BACKUP_SUFFIX + time.strftime("%Y%m%dT%H%M%S"))
        backup.write_bytes(original.encode("utf-8"))
        temporary = target.with_name("." + target.name + ".repair.tmp")
        temporary.write_text(repaired, encoding="utf-8")
        os.replace(temporary, target)
        report["backup"] = str(backup)
    return report
