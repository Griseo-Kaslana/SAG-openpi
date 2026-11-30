"""Exercise the documented summary commands in the simulator client's Python."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("benchmark", ["libero", "libero_plus"])
def test_summary_command_runs_in_client_environment(tmp_path, benchmark):
    output = tmp_path / "evaluation"
    results = output / "results"
    results.mkdir(parents=True)
    records = [
        {"task_suite": "libero_spatial", "task_id": 0, "episode_idx": i, "success": success}
        for i, success in enumerate([True, False])
    ]
    (results / "episodes.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    classification = tmp_path / "classification.json"
    classification.write_text(json.dumps({"libero_spatial": [{"id": 1, "category": "Language"}]}))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(
            None,
            [
                str(ROOT / "packages/openpi-client/src"),
                env.get("PYTHONPATH"),
            ],
        )
    )
    env["LIBERO_PLUS_CLASSIFICATION_PATH"] = str(classification)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"summarize_{benchmark}_eval.py"), str(output)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads((output / "summary.json").read_text())
    assert summary["overall"] == {"successes": 1, "episodes": 2, "success_rate": 50.0}
    if benchmark == "libero_plus":
        assert summary["categories"]["Language"]["success_rate"] == 50.0
        assert summary["macro_success_rate"] == 50.0
        assert summary["suites"]["libero_goal"]["success_rate"] is None
