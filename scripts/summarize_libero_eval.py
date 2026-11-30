"""Aggregate task-sharded LIBERO evaluation results."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from openpi_client import episode_records


def _load_records(result_dir: pathlib.Path) -> list[dict]:
    records = []
    for path in sorted(result_dir.glob("*.jsonl")):
        records.extend(episode_records.read_records(path))
    return records


def _success_stats(records: list[dict], suite: str | None = None) -> dict:
    selected = [record for record in records if suite is None or record["task_suite"] == suite]
    successes = sum(bool(record["success"]) for record in selected)
    episodes = len(selected)
    return {
        "successes": successes,
        "episodes": episodes,
        "success_rate": 100.0 * successes / episodes if episodes else 0.0,
    }


def _timing_stats(records: list[dict], key: str) -> dict:
    values = [float(value) for record in records for value in record.get(key, [])]
    if not values:
        return {"count": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "p50": float(np.quantile(array, 0.50)),
        "p95": float(np.quantile(array, 0.95)),
    }


def main(result_root: pathlib.Path) -> None:
    result_dir = result_root / "results"
    records = _load_records(result_dir)
    if not records:
        raise ValueError(f"No result records found in {result_dir}")

    suites = sorted({record["task_suite"] for record in records})
    suite_stats = {suite: _success_stats(records, suite) for suite in suites}
    summary = {
        "method": result_root.name,
        "suites": suite_stats,
        "overall": _success_stats(records),
        "macro_success_rate": float(np.mean([stats["success_rate"] for stats in suite_stats.values()])),
        "policy_overall_ms": _timing_stats(records, "policy_overall_samples_ms"),
        "server_overall_ms": _timing_stats(records, "server_overall_samples_ms"),
    }
    output = result_root / "summary.json"
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
