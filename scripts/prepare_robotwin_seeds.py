"""Prepare reusable RoboTwin scene seeds and instructions before evaluation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robotwin-root", type=Path, default=Path(os.environ.get("ROBOTWIN_ROOT", ROOT / "third_party/RoboTwin"))
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/robotwin/seeds")
    parser.add_argument("--tasks", nargs="+", default=["all"])
    parser.add_argument("--settings", nargs="+", choices=("clean", "randomized"), default=["clean", "randomized"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episode-count", type=int, default=100)
    args = parser.parse_args()
    if args.episode_count < 1:
        parser.error("--episode-count must be positive")
    robotwin = args.robotwin_root.resolve()
    output = args.output_dir.resolve()
    available = yaml.safe_load((robotwin / "task_config/_eval_step_limit.yml").read_text())
    tasks = sorted(available) if args.tasks == ["all"] else args.tasks
    if set(tasks) - set(available):
        parser.error("Unknown task name")
    output.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        for setting in args.settings:
            path = output / f"{task}_{setting}.json"
            if path.exists():
                saved = json.loads(path.read_text())
                expected = {
                    "task_name": task,
                    "task_config": f"demo_{setting}",
                    "seed_arg": args.seed,
                    "instruction_type": "unseen",
                    "target_count": args.episode_count,
                }
                if any(saved.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"Settings differ from {path}. Choose a new --output-dir")
                if len(saved["episodes"]) != args.episode_count:
                    raise ValueError(f"Incomplete seed list: {path}")
                print(f"Reusing {path}", flush=True)
                continue
            command = [
                sys.executable,
                str(ROOT / "examples/robotwin/freeze_seeds.py"),
                "--output",
                str(path),
                "--target-count",
                str(args.episode_count),
                "--",
                "--config",
                str(ROOT / "examples/robotwin/deploy_policy.yml"),
                "--overrides",
                "--task_name",
                task,
                "--task_config",
                f"demo_{setting}",
                "--seed",
                str(args.seed),
                "--instruction_type",
                "unseen",
                "--ckpt_setting",
                "seed_preparation",
                "--policy_name",
                "pi05_openpi",
            ]
            subprocess.run(command, cwd=robotwin, check=True)


if __name__ == "__main__":
    main()
