"""Task identities shared by LIBERO-Plus resume and result aggregation."""

from __future__ import annotations

from pathlib import Path

from openpi_client import episode_records


def read_results(directory: Path, *, repair: bool = False) -> list[dict]:
    """Read task journals, including the older worker-based output layout.

    Duplicate outcomes agree or need explicit resolution. File names and mtimes
    cannot establish which of two conflicting experiment results is valid.
    """
    records = {}
    sources = {}
    for path in sorted(directory.glob("*.jsonl")):
        for record in episode_records.read_records(path, repair=repair):
            identity = (record["task_suite"], int(record["task_id"]), int(record["episode_idx"]))
            previous = records.get(identity)
            if previous is not None:
                for key in ("success", "episode_seed", "task_description"):
                    if previous.get(key) != record.get(key):
                        raise ValueError(
                            f"Conflicting results for {identity} in {sources[identity]} and {path}. "
                            "Resolve these records before resuming or summarizing."
                        )
            else:
                records[identity] = record
                sources[identity] = path
    return list(records.values())
