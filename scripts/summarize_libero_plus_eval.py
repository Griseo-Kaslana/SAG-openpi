"""Aggregate LIBERO-plus results, including official seven-category rates."""

from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np
from openpi_client import libero_results

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _classification_path() -> pathlib.Path:
    explicit = os.environ.get("LIBERO_PLUS_CLASSIFICATION_PATH")
    if explicit:
        return pathlib.Path(explicit)
    source_root = pathlib.Path(os.environ.get("LIBERO_PLUS_SOURCE_DIR", "third_party/LIBERO-plus"))
    return source_root / "libero/libero/benchmark/task_classification.json"


def _load_records(result_dir: pathlib.Path) -> list[dict]:
    return libero_results.read_results(result_dir)


def _success_stats(records: list[dict], suite: str | None = None) -> dict:
    selected = [record for record in records if suite is None or record["task_suite"] == suite]
    successes = sum(bool(record["success"]) for record in selected)
    episodes = len(selected)
    return {
        "successes": successes,
        "episodes": episodes,
        "success_rate": 100.0 * successes / episodes if episodes else None,
    }


def _category_stats(records: list[dict]) -> dict:
    classification = json.loads(_classification_path().read_text())
    task_category = {
        (suite, int(entry["id"]) - 1): entry["category"]
        for suite, entries in classification.items()
        for entry in entries
    }
    grouped = {}
    for record in records:
        category = task_category[(record["task_suite"], int(record["task_id"]))]
        grouped.setdefault(category, []).append(record)
    return {category: _success_stats(category_records) for category, category_records in sorted(grouped.items())}


def main(result_root: pathlib.Path) -> None:
    result_dir = result_root / "results"
    records = _load_records(result_dir)
    if not records:
        raise ValueError(f"No result records found in {result_dir}")
    suite_stats = {suite: _success_stats(records, suite) for suite in SUITES}
    summary = {
        "method": result_root.name,
        "suites": suite_stats,
        "overall": _success_stats(records),
        "macro_success_rate": float(
            np.mean([stats["success_rate"] for stats in suite_stats.values() if stats["episodes"]])
        ),
        "categories": _category_stats(records),
    }
    output = result_root / "summary.json"
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
