"""Task-sharded, resumable LIBERO-plus evaluation worker."""
# ruff: noqa: E402 -- Prepare paths before LIBERO's interactive import.

from __future__ import annotations

import collections
import contextlib
import dataclasses
import io
import logging
import pathlib
import time

from openpi_client import episode_records
from openpi_client import libero_config
from openpi_client import libero_results
from openpi_client.libero_initial_states import get_task_init_states

libero_config.ensure_libero_config(pathlib.Path(__file__).resolve().parents[2] / ".runtime/libero-plus")

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero_plus_seeding import apply_plus_seed
from libero_plus_seeding import derive_episode_seed
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tyro


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5
    num_steps_wait: int = 30
    tasks_file: pathlib.Path = pathlib.Path("tasks.txt")
    output_file: pathlib.Path = pathlib.Path("results.jsonl")
    output_dir: pathlib.Path | None = None
    seed: int = 42
    local_policy: bool = False
    checkpoint_dir: str = "checkpoints/pi05_libero_pytorch"
    action_infer_mode: str = "base"
    num_inference_steps: int = 10
    sag_residual_threshold: float = 0.40
    sag_residual_window_size: int = 4
    sag_coupling_lambda: float = 0.1
    sag_coupling_window_size: int = 4
    sag_coupling_lambda_last_step: float | None = None


def _max_steps(task_suite_name: str) -> int:
    return {
        "libero_spatial": 400,
        "libero_object": 400,
        "libero_goal": 400,
        "libero_10": 700,
        "libero_90": 700,
    }[task_suite_name]


def _get_plus_env(task, resolution: int, seed: int):
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(task_bddl_file),
        camera_heights=resolution,
        camera_widths=resolution,
    )
    env.seed(seed)
    return env, task.language


def _quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * np.arccos(quat[3])) / den


def _load_completed(output_file: pathlib.Path) -> set[tuple[str, int, int]]:
    return {
        (record["task_suite"], int(record["task_id"]), int(record["episode_idx"]))
        for record in episode_records.read_records(output_file, repair=True)
    }


def _append_record(output_file: pathlib.Path, record: dict) -> None:
    episode_records.append_record(output_file, record)


def main(args: Args) -> None:
    task_suite_cache = {}
    if args.output_dir is not None:
        if args.output_file != pathlib.Path("results.jsonl"):
            raise ValueError("Choose either --output-dir or --output-file")
        completed = {
            (record["task_suite"], int(record["task_id"]), int(record["episode_idx"]))
            for record in libero_results.read_results(args.output_dir, repair=True)
        }
    else:
        completed = _load_completed(args.output_file)
    with args.tasks_file.open() as f:
        tasks = [line.strip().split(",", 1) for line in f if line.strip()]
    if not tasks:
        raise ValueError(f"No tasks found in {args.tasks_file}")
    tasks = [(suite, task_id) for suite, task_id in tasks if (suite, int(task_id), 0) not in completed]
    if not tasks:
        logging.info("All assigned tasks are already complete")
        return
    if args.local_policy:
        from openpi.serving.local_eval_policy import create_local_eval_policy

        client = create_local_eval_policy(
            benchmark="libero",
            checkpoint_dir=args.checkpoint_dir,
            action_infer_mode=args.action_infer_mode,
            num_inference_steps=args.num_inference_steps,
            sample_options={name: value for name, value in vars(args).items() if name.startswith("sag_")},
        )
    else:
        client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    for suite_name, task_id_text in tasks:
        task_id = int(task_id_text)
        episode_idx = 0
        if (suite_name, task_id, episode_idx) in completed:
            continue
        if suite_name not in task_suite_cache:
            with contextlib.redirect_stdout(io.StringIO()):
                task_suite_cache[suite_name] = benchmark.get_benchmark_dict()[suite_name]()
        task_suite = task_suite_cache[suite_name]
        task = task_suite.get_task(task_id)
        initial_states = get_task_init_states(task_suite, task_id)
        episode_seed = derive_episode_seed(args.seed, suite_name, task_id, episode_idx)
        apply_plus_seed(episode_seed)
        env, task_description = _get_plus_env(task, 256, episode_seed)
        try:
            episode_start = time.perf_counter()
            env.reset()
            obs = env.set_init_state(initial_states[episode_idx])
            action_plan = collections.deque()
            t = 0
            done = False
            model_calls = 0

            while t < _max_steps(suite_name) + args.num_steps_wait:
                if t < args.num_steps_wait:
                    obs, _, done, _ = env.step([0.0] * 6 + [-1.0])
                    t += 1
                    continue

                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
                wrist_img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                )

                if not action_plan:
                    element = {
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
                    result = client.infer(element)
                    action_chunk = result["actions"]
                    if len(action_chunk) < args.replan_steps:
                        raise ValueError(
                            f"Policy returned {len(action_chunk)} actions, expected at least {args.replan_steps}"
                        )
                    action_plan.extend(action_chunk[: args.replan_steps])
                    model_calls += 1

                action = action_plan.popleft()
                obs, _, done, _ = env.step(action.tolist())
                if done:
                    break
                t += 1

            record = {
                "task_suite": suite_name,
                "task_id": task_id,
                "task_description": task_description,
                "episode_idx": episode_idx,
                "episode_seed": episode_seed,
                "success": bool(done),
                "steps": t,
                "wall_ms": (time.perf_counter() - episode_start) * 1000.0,
                "model_calls": model_calls,
            }
            output = (
                args.output_dir / f"{suite_name}_task{task_id}.jsonl"
                if args.output_dir is not None
                else args.output_file
            )
            _append_record(output, record)
            completed.add((suite_name, task_id, episode_idx))
            logging.info("%s task=%d success=%s steps=%d", suite_name, task_id, done, t)
        finally:
            close_fn = getattr(env, "close", None)
            if close_fn is not None:
                close_fn()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(tyro.cli(Args))
