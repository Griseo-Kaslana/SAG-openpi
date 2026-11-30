"""Capture raw PI0.5 LIBERO-plus observations for paired latency benchmarks."""

import contextlib
import dataclasses
import io
import pathlib

from eval_worker import _get_plus_env
from eval_worker import _quat2axisangle
from libero.libero import benchmark
from libero_plus_seeding import apply_plus_seed
from libero_plus_seeding import derive_episode_seed
import numpy as np
from openpi_client.libero_initial_states import get_task_init_states
import torch
import tyro


@dataclasses.dataclass
class Args:
    output_dir: pathlib.Path = pathlib.Path("outputs/latency/libero-plus/inputs")
    tasks: str = "libero_spatial:0,libero_object:0,libero_goal:0,libero_10:0"
    seed: int = 42


def _to_tensor(value):
    if isinstance(value, (str, bytes)):
        return value
    return torch.as_tensor(np.asarray(value))


def _tree_map(fn, tree):
    if isinstance(tree, dict):
        return {key: _tree_map(fn, value) for key, value in tree.items()}
    if isinstance(tree, list):
        return [_tree_map(fn, value) for value in tree]
    if isinstance(tree, tuple):
        return tuple(_tree_map(fn, value) for value in tree)
    return fn(tree)


def main(args: Args) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for selection in args.tasks.split(","):
        suite_name, task_id = selection.strip().split(":")
        task_id = int(task_id)
        episode_seed = derive_episode_seed(args.seed, suite_name, task_id, 0)
        apply_plus_seed(episode_seed)
        with contextlib.redirect_stdout(io.StringIO()):
            task_suite = benchmark.get_benchmark_dict()[suite_name]()
        task = task_suite.get_task(task_id)
        initial_states = get_task_init_states(task_suite, task_id)
        env, task_description = _get_plus_env(task, 256, episode_seed)
        try:
            env.reset()
            obs = env.set_init_state(initial_states[0])
            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            raw_observation = {
                "observation/image": img,
                "observation/wrist_image": wrist_img,
                "observation/state": np.concatenate(
                    (
                        obs["robot0_eef_pos"],
                        _quat2axisangle(obs["robot0_eef_quat"]),
                        obs["robot0_gripper_qpos"],
                    )
                ),
                "prompt": str(task_description),
            }
            raw_observation = _tree_map(_to_tensor, raw_observation)
            output = {
                "format_version": 1,
                "metadata": {
                    "task_suite": suite_name,
                    "task_id": task_id,
                    "task_description": task_description,
                    "input_seed": episode_seed,
                    "preprocessing": "raw_libero_plus_observation_v1",
                    "initial_state_index": 0,
                    "action_horizon": 10,
                    "action_dim": 32,
                },
                "raw_observation": raw_observation,
            }
            output_path = args.output_dir / f"pi05_{suite_name}_task{task_id}_seed{episode_seed}.pt"
            torch.save(output, output_path)
            print(f"Saved {output_path}")
        finally:
            close_fn = getattr(env, "close", None)
            if close_fn is not None:
                close_fn()


if __name__ == "__main__":
    main(tyro.cli(Args))
