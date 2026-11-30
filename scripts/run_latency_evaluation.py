"""Capture simulator observations or time the PyTorch policy on saved inputs."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def build_command(args, overrides):
    inputs = (args.input_dir or ROOT / "outputs" / "latency" / args.benchmark / "inputs").resolve()
    output = (args.output_dir or ROOT / "outputs" / "latency" / args.benchmark).resolve()
    if args.command == "run":
        script = "benchmark_pi05_robotwin_latency.py" if args.benchmark == "robotwin" else "benchmark_pi05_latency.py"
        return [
            sys.executable,
            str(ROOT / "scripts" / script),
            "--input-dir",
            str(inputs),
            "--output-dir",
            str(output),
            *overrides,
        ], ROOT
    script = ROOT / "examples" / args.benchmark.replace("-", "_") / "capture_latency_inputs.py"
    command = [sys.executable, str(script), "--output-dir", str(inputs)]
    if args.benchmark == "robotwin":
        seed_dir = (args.seed_list_dir or ROOT / "outputs/robotwin/seeds").resolve()
        command += ["--seed-list-dir", str(seed_dir), "--deploy-yml", str(ROOT / "examples/robotwin/deploy_policy.yml")]
        return [*command, *overrides], args.robotwin_root.resolve()
    return [*command, *overrides], ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("capture", "run"))
    parser.add_argument("--benchmark", required=True, choices=("libero", "libero-plus", "robotwin"))
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed-list-dir", type=Path)
    parser.add_argument(
        "--robotwin-root", type=Path, default=Path(os.environ.get("ROBOTWIN_ROOT", ROOT / "third_party/RoboTwin"))
    )
    args, overrides = parser.parse_known_args()
    command, cwd = build_command(args, overrides)
    return subprocess.call(command, cwd=cwd)


if __name__ == "__main__":
    raise SystemExit(main())
