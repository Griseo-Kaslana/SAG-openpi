"""Frozen-list helpers for retryable RoboTwin episode records."""

import json
import pathlib
import sys

from openpi_client import episode_records


def _evaluated_indices(path: pathlib.Path) -> set[int]:
    """Return recorded episodes, including excluded environment failures and timeouts."""
    evaluated: set[int] = set()
    for record in episode_records.read_records(path):
        if record.get("state") in {"evaluated", "env_failed", "timeout_failed"}:
            evaluated.add(int(record["episode_index"]))
    return evaluated


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: robotwin_first_missing.py [--count-only] ...")
    if sys.argv[1] == "--count-only":
        jsonl, lo, hi = pathlib.Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        evaluated = _evaluated_indices(jsonl)
        print(sum(lo <= idx < hi for idx in evaluated))
        return

    if sys.argv[1] == "--inflight":
        jsonl, start = pathlib.Path(sys.argv[2]), int(sys.argv[3])
        progress = jsonl.with_name(f"{jsonl.stem}.{start}.progress.json")
        if progress.exists():
            entry = json.loads(progress.read_text(encoding="utf-8"))
            if int(entry["episode_index"]) not in _evaluated_indices(jsonl):
                print(entry["episode_index"], entry["raw_seed"])
        return

    jsonl, seed_list, n = sys.argv[1], pathlib.Path(sys.argv[2]), int(sys.argv[3])
    start = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    evaluated = _evaluated_indices(pathlib.Path(jsonl))
    frozen = json.loads(seed_list.read_text(encoding="utf-8"))
    for entry in frozen["episodes"][start : start + n]:
        idx = int(entry["episode_index"])
        if idx not in evaluated:
            print(idx, entry["raw_seed"])
            return


if __name__ == "__main__":
    main()
