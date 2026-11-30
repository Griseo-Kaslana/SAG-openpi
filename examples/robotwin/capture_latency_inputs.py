#!/usr/bin/env python3
"""Capture fixed pi05_robotwin inputs for the paired latency benchmark.

Initializes the nine RoboTwin task environments used by the paired latency
protocol from the frozen seed lists (same distribution as the evaluation) and
saves the first observation of each in the format expected by
scripts/benchmark_pi05_robotwin_latency.py.

Run with the RoboTwin root as the working directory, in its simulator environment.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


def _seed_entry(seed_dir: Path, cache_dir: Path, robotwin_root: Path, condition: str) -> dict:
    task, setting = condition.rsplit("_", 1)
    if setting not in ("clean", "randomized"):
        raise ValueError(f"Unknown setting in {condition}")
    path = seed_dir / f"{condition}.json"
    if not path.exists():
        # Keep one-scene latency lists separate from full task-evaluation lists.
        path = cache_dir / f"{condition}.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve().parents[2] / "scripts/prepare_robotwin_seeds.py"),
            "--robotwin-root",
            str(robotwin_root),
            "--output-dir",
            str(cache_dir),
            "--tasks",
            task,
            "--settings",
            setting,
            "--episode-count",
            "1",
            "--seed",
            "42",
        ]
        subprocess.run(command, check=True)
    frozen = json.loads(path.read_text())
    expected = {"task_name": task, "task_config": f"demo_{setting}", "seed_arg": 42, "instruction_type": "unseen"}
    if any(frozen.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Seed settings differ from the capture configuration: {path}")
    episodes = frozen.get("episodes", [])
    if not episodes or len(episodes) != frozen.get("target_count"):
        raise ValueError(f"Incomplete seed list: {path}")
    return episodes[0]


def _capture_scene(eval_policy, user_config, entry):
    captured = {}

    def capture_eval(task_name, TASK_ENV, config, model, st_seed, test_num=1, **kwargs):  # noqa: N803 -- Official callback.
        config = dict(config)
        config["eval_mode"] = True
        config["eval_video_log"] = False
        config.pop("eval_video_save_dir", None)
        try:
            TASK_ENV.setup_demo(
                now_ep_num=int(entry["episode_index"]), seed=int(entry["raw_seed"]), is_test=True, **config
            )
            TASK_ENV.set_instruction(instruction=entry["instruction"])
            captured["obs"] = copy.deepcopy(TASK_ENV.get_obs())
            return st_seed, 0
        finally:
            try:
                TASK_ENV.close_env(clear_cache=True)
            except Exception:
                logging.exception("RoboTwin cleanup failed after latency capture")

    real_decorator = eval_policy.eval_function_decorator

    def decorator_without_model(policy_name, model_name):
        if model_name == "get_model":
            return lambda usr_args: None
        return real_decorator(policy_name, model_name)

    official = eval_policy.eval_policy
    eval_policy.eval_function_decorator = decorator_without_model
    eval_policy.eval_policy = capture_eval
    try:
        eval_policy.main(user_config)
    finally:
        eval_policy.eval_policy = official
        eval_policy.eval_function_decorator = real_decorator
    return captured["obs"]


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed-list-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--conditions",
        default=(
            "click_bell_clean,hanging_mug_clean,hanging_mug_randomized,"
            "move_stapler_pad_clean,open_laptop_clean,open_microwave_randomized,"
            "put_object_cabinet_randomized,stack_blocks_two_clean,turn_switch_clean"
        ),
    )
    p.add_argument("--deploy-yml", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    robotwin_root = Path.cwd()
    script_dir = robotwin_root / "script"
    sys.path.insert(0, str(script_dir))

    import eval_policy
    from test_render import Sapien_TEST

    Sapien_TEST()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for condition in args.conditions.split(","):
        task_name, setting = condition.rsplit("_", 1)
        entry = _seed_entry(args.seed_list_dir, args.output_dir.parent / "seeds", robotwin_root, condition)
        sys.argv = [
            str(script_dir / "eval_policy.py"),
            "--config",
            str(args.deploy_yml),
            "--overrides",
            "--task_config",
            f"demo_{setting}",
            "--task_name",
            task_name,
            "--ckpt_setting",
            "latency_capture",
            "--seed",
            "42",
            "--policy_name",
            "pi05_openpi",
            "--instruction_type",
            "unseen",
            "--eval_num_episodes",
            "1",
        ]
        user_config = eval_policy.parse_args_and_config()

        obs = _capture_scene(eval_policy, user_config, entry)
        raw_observation = {
            "state": torch.as_tensor(np.asarray(obs["joint_action"]["vector"])),
            "images": {
                "cam_high": torch.as_tensor(np.transpose(obs["observation"]["head_camera"]["rgb"], (2, 0, 1))),
                "cam_left_wrist": torch.as_tensor(np.transpose(obs["observation"]["left_camera"]["rgb"], (2, 0, 1))),
                "cam_right_wrist": torch.as_tensor(np.transpose(obs["observation"]["right_camera"]["rgb"], (2, 0, 1))),
            },
            "prompt": str(entry["instruction"]),
        }
        output = {
            "format_version": 1,
            "metadata": {
                "condition": condition,
                "episode_index": int(entry["episode_index"]),
                "raw_seed": int(entry["raw_seed"]),
                "instruction": str(entry["instruction"]),
                "preprocessing": "raw_robotwin_observation_v1",
                "eval_mode": True,
                "action_horizon": 32,
                "action_dim": 32,
            },
            "raw_observation": raw_observation,
        }
        out = args.output_dir / f"pi05_robotwin_{condition}.pt"
        torch.save(output, out)
        print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
