"""Append and recover episode journals shared by simulator workers."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import warnings


@contextlib.contextmanager
def _locked(path: Path):
    # A separate lock also protects readers while a writer repairs the tail.
    with path.with_name(path.name + ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            if lock.seek(0, os.SEEK_END) == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _read(stream, path: Path, repair: bool):
    stream.seek(0)
    data = stream.read()
    records = []
    offset = 0
    lines = data.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.strip():
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if index != len(lines) - 1 or line.endswith(b"\n"):
                    raise ValueError(f"Invalid episode record at {path}:{index + 1}") from error
                # Only an unfinished final line may be discarded, never earlier records.
                if repair:
                    stream.seek(offset)
                    stream.truncate()
                    warnings.warn(f"Removed unfinished final record from {path}", RuntimeWarning, stacklevel=2)
                return records
            if not isinstance(record, dict):
                raise ValueError(f"Expected an episode object at {path}:{index + 1}")
            records.append(record)
        offset += len(line)
    if repair and data and not data.endswith(b"\n"):
        stream.seek(0, os.SEEK_END)
        stream.write(b"\n")
    return records


def read_records(path: Path, *, repair: bool = False) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with _locked(path), path.open("r+b" if repair else "rb") as stream:
        records = _read(stream, path, repair)
        if repair:
            stream.flush()
            os.fsync(stream.fileno())
        return records


def append_record(path: Path, record: dict, *, unique_key: str | None = None) -> bool:
    path = Path(path)
    payload = (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(path), path.open("r+b" if path.exists() else "w+b") as stream:
        records = _read(stream, path, repair=True)
        if unique_key is not None and any(item[unique_key] == record[unique_key] for item in records):
            stream.flush()
            os.fsync(stream.fileno())
            return False
        stream.seek(0, os.SEEK_END)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return True
