"""Record a timed-out episode without replacing an already finished result."""

from pathlib import Path
import sys
import time

from openpi_client import episode_records


def mark_timeout(path: Path, idx: int, raw: int) -> None:
    episode_records.append_record(
        path,
        {"episode_index": idx, "raw_seed": raw, "state": "timeout_failed", "started_at_unix_s": time.time()},
        unique_key="episode_index",
    )


if __name__ == "__main__":
    mark_timeout(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
