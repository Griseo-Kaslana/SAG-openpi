"""Task-sharded, resumable LIBERO evaluation worker."""
# ruff: noqa: E402 -- Prepare paths before LIBERO's interactive import.

from __future__ import annotations

import collections
import dataclasses
import logging
import pathlib
import time

from openpi_client import episode_records
from openpi_client import libero_config
from openpi_client.libero_initial_states import get_task_init_states

libero_config.ensure_libero_config(pathlib.Path(__file__).resolve().parents[2] / ".runtime/libero")

from libero.libero import benchmark
from main import LIBERO_DUMMY_ACTION
from main import LIBERO_ENV_RESOLUTION
from main import _get_libero_env
from main import _quat2axisangle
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
    task_suite_name: str = "libero_spatial"
    task_ids: str = "0"
    num_trials_per_task: int = 50
    num_steps_wait: int = 10
    output_file: pathlib.Path = pathlib.Path("data/libero/results.jsonl")
    seed: int = 7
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
        "libero_spatial": 220,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 520,
        "libero_90": 400,
    }[task_suite_name]


def _load_completed(output_file: pathlib.Path) -> set[tuple[str, int, int]]:
    return {
        (record["task_suite"], int(record["task_id"]), int(record["episode_idx"]))
        for record in episode_records.read_records(output_file, repair=True)
    }


def _timing_summary(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "p50": float(np.quantile(array, 0.50)),
        "p95": float(np.quantile(array, 0.95)),
    }


def _append_record(output_file: pathlib.Path, record: dict) -> None:
    episode_records.append_record(output_file, record)


def main(args: Args) -> None:
    task_ids = [int(value) for value in args.task_ids.split(",") if value.strip()]
    if not task_ids:
        raise ValueError("task_ids must contain at least one task id")
    if args.num_trials_per_task <= 0:
        raise ValueError("num_trials_per_task must be positive")

    np.random.seed(args.seed)
    task_suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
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
    completed = _load_completed(args.output_file)

    for task_id in task_ids:
        if all(
            (args.task_suite_name, task_id, episode_idx) in completed for episode_idx in range(args.num_trials_per_task)
        ):
            logging.info("Skipping completed %s task %d", args.task_suite_name, task_id)
            continue

        task = task_suite.get_task(task_id)
        initial_states = get_task_init_states(task_suite, task_id)
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
        try:
            for episode_idx in range(args.num_trials_per_task):
                if (args.task_suite_name, task_id, episode_idx) in completed:
                    continue

                episode_start = time.perf_counter()
                env.reset()
                obs = env.set_init_state(initial_states[episode_idx])
                action_plan = collections.deque()
                t = 0
                done = False
                policy_times = []
                server_times = []

                while t < _max_steps(args.task_suite_name) + args.num_steps_wait:
                    if t < args.num_steps_wait:
                        obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                    )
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
                        if "infer_ms" in result.get("policy_timing", {}):
                            policy_times.append(float(result["policy_timing"]["infer_ms"]))
                        if "infer_ms" in result.get("server_timing", {}):
                            server_times.append(float(result["server_timing"]["infer_ms"]))

                    action = action_plan.popleft()
                    obs, _, done, _ = env.step(action.tolist())
                    if done:
                        break
                    t += 1

                record = {
                    "task_suite": args.task_suite_name,
                    "task_id": task_id,
                    "task_description": task_description,
                    "episode_idx": episode_idx,
                    "seed": args.seed,
                    "success": bool(done),
                    "steps": t,
                    "wall_ms": (time.perf_counter() - episode_start) * 1000.0,
                    "model_calls": len(policy_times),
                    "policy_overall_ms": _timing_summary(policy_times),
                    "server_overall_ms": _timing_summary(server_times),
                    "policy_overall_samples_ms": policy_times,
                    "server_overall_samples_ms": server_times,
                }
                _append_record(args.output_file, record)
                completed.add((args.task_suite_name, task_id, episode_idx))
                logging.info(
                    "%s task=%d episode=%d success=%s steps=%d",
                    args.task_suite_name,
                    task_id,
                    episode_idx,
                    done,
                    t,
                )
        finally:
            close_fn = getattr(env, "close", None)
            if close_fn is not None:
                close_fn()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(tyro.cli(Args))
