"""Save latency means and sample standard deviations without requiring a baseline."""

import csv
import json
from pathlib import Path


def write_summary(output_dir: Path, summary: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    rows = []
    for method, metrics in summary.items():
        row = {"method": method}
        for stage in ("visual", "action", "overall"):
            timing = metrics[stage]["cuda_event_ms"]
            for field in ("mean_ms", "std_ms", "count"):
                row[f"{stage}_{field}"] = timing[field]
        rows.append(row)
    if rows:
        with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
