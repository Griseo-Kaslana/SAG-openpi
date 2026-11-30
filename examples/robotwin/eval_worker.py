#!/usr/bin/env python3
"""Frozen-seed RoboTwin evaluation worker for an openpi policy.

Each episode replays a saved scene seed and instruction. The evaluator uses
RoboTwin joint actions and its per-task step limit, resetting between episodes.

The policy can run in a separate ``serve_policy.py`` process or in this worker.
Observations follow the RoboTwin official openpi
integration (``policy/pi05``): head/right/left cameras mapped to
cam_high/cam_right_wrist/cam_left_wrist as CHW uint8, 14-DoF joint vector as
state, frozen instruction as prompt.

Run with the RoboTwin root as the working directory.
"""

from __future__ import annotations

import argparse
from collections import deque
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from openpi_client import episode_records


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-list", type=Path, required=True, help="Frozen seed/instruction list JSON.")
    parser.add_argument("--start-index", type=int, default=0, help="First position in the frozen list to evaluate.")
    parser.add_argument(
        "--episode-count", type=int, required=True, help="How many frozen episodes to evaluate in this process."
    )
    parser.add_argument(
        "--env-init-retries", type=int, default=3, help="Retries when rollout-stage setup_demo fails for a seed."
    )
    parser.add_argument(
        "--episodes-output", type=Path, required=True, help="JSONL file receiving one record per finished episode."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--local-policy", action="store_true")
    parser.add_argument("--checkpoint-dir", default="checkpoints/pi05_robotwin2_motus")
    parser.add_argument("--action-infer-mode", default="base")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--sag-residual-threshold", type=float, default=0.40)
    parser.add_argument("--sag-residual-window-size", type=int, default=8)
    parser.add_argument("--sag-coupling-lambda", type=float, default=0.1)
    parser.add_argument("--sag-coupling-window-size", type=int, default=4)
    parser.add_argument(
        "--sag-coupling-lambda-last-step",
        type=lambda value: None if value.lower() in {"none", "null"} else float(value),
        default=0.01,
    )
    parser.add_argument(
        "--replan-steps",
        type=int,
        default=32,
        help="Actions executed per inference (RoboTwin official openpi "
        "convention: execute the full chunk; Motus pi05 chunk = 32).",
    )
    parser.add_argument(
        "eval_args",
        nargs=argparse.REMAINDER,
        help="official eval_policy.py arguments, preceded by --",
    )
    parsed = parser.parse_args()
    if parsed.eval_args[:1] == ["--"]:
        parsed.eval_args = parsed.eval_args[1:]
    if not parsed.eval_args:
        parser.error("official evaluator arguments are required after --")
    if parsed.episode_count < 1 or parsed.replan_steps < 1 or parsed.env_init_retries < 0:
        parser.error("episode count and replan steps must be positive, retries must be nonnegative")
    return parsed


def _prime_rollout_state(TASK_ENV, task_name: str) -> None:  # noqa: N803 -- Match the RoboTwin environment name.
    """Refresh play_once-only attributes needed by check_success each episode.

    The frozen protocol skips the expert check (play_once), but some task
    envs assign attributes there that check_success() later reads.  All of
    them are deterministic functions of the scene (hence of the frozen seed).
    The environment object is reused, so previous values must be overwritten.
    """
    if task_name in ("place_object_scale", "put_object_cabinet"):
        from envs.utils.action import ArmTag

        TASK_ENV.arm_tag = ArmTag("right" if TASK_ENV.object.get_pose().p[0] > 0 else "left")
        if task_name == "put_object_cabinet":
            TASK_ENV.origin_z = TASK_ENV.object.get_pose().p[2]
    elif task_name == "open_laptop":
        from envs.utils.action import ArmTag
        from envs.utils.transforms import get_face_prod

        face_prod = get_face_prod(TASK_ENV.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
        TASK_ENV.arm_tag = ArmTag("left" if face_prod > 0 else "right")


def _load_done_indices(path: Path) -> set[int]:
    return {
        int(record["episode_index"])
        for record in episode_records.read_records(path, repair=True)
        if record.get("state") in {"evaluated", "env_failed", "timeout_failed"}
    }


def _build_policy_observation(observation: dict, instruction: str) -> dict:
    """Package a RoboTwin observation for the openpi aloha-style policy.

    Mirrors the RoboTwin official openpi integration (policy/pi05 pi_model.py):
    img_arr[0]=head->cam_high, img_arr[1]=right->cam_right_wrist,
    img_arr[2]=left->cam_left_wrist, each transposed HWC->CHW.
    """
    return {
        "state": np.asarray(observation["joint_action"]["vector"]),
        "images": {
            "cam_high": np.transpose(observation["observation"]["head_camera"]["rgb"], (2, 0, 1)),
            "cam_left_wrist": np.transpose(observation["observation"]["left_camera"]["rgb"], (2, 0, 1)),
            "cam_right_wrist": np.transpose(observation["observation"]["right_camera"]["rgb"], (2, 0, 1)),
        },
        "prompt": instruction,
    }


def main() -> None:
    args = _parse_args()

    robotwin_root = Path.cwd()
    script_dir = robotwin_root / "script"
    if not script_dir.is_dir():
        raise FileNotFoundError(f"run from the RoboTwin root, missing: {script_dir}")
    sys.path.insert(0, str(script_dir))

    seed_list_path = args.seed_list.resolve()
    frozen = json.loads(seed_list_path.read_text(encoding="utf-8"))
    episodes = frozen["episodes"]
    if args.start_index < 0 or args.start_index + args.episode_count > len(episodes):
        raise ValueError(
            f"chunk [{args.start_index}, {args.start_index + args.episode_count}) "
            f"outside frozen list of {len(episodes)} episodes"
        )
    chunk = episodes[args.start_index : args.start_index + args.episode_count]

    args.episodes_output.parent.mkdir(parents=True, exist_ok=True)
    progress_file = args.episodes_output.with_name(f"{args.episodes_output.stem}.{args.start_index}.progress.json")
    progress_file.unlink(missing_ok=True)
    done_indices = _load_done_indices(args.episodes_output)

    sys.argv = [str(script_dir / "eval_policy.py"), *args.eval_args]
    import eval_policy
    from test_render import Sapien_TEST

    Sapien_TEST()
    user_config = eval_policy.parse_args_and_config()
    for saved_key, config_key in (
        ("task_name", "task_name"),
        ("task_config", "task_config"),
        ("instruction_type", "instruction_type"),
        ("seed_arg", "seed"),
    ):
        if saved_key in frozen and frozen[saved_key] != user_config[config_key]:
            raise ValueError(f"Seed-list {saved_key} does not match the requested evaluation")

    if args.local_policy:
        from openpi.serving.local_eval_policy import create_local_eval_policy

        client = create_local_eval_policy(
            benchmark="robotwin",
            checkpoint_dir=args.checkpoint_dir,
            action_infer_mode=args.action_infer_mode,
            num_inference_steps=args.num_inference_steps,
            sample_options={name: value for name, value in vars(args).items() if name.startswith("sag_")},
        )
    else:
        from openpi_client import websocket_client_policy as _websocket_client_policy

        client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    outcome = {"evaluated": 0, "successes": 0, "env_failed": 0}

    def frozen_eval(
        task_name: str,
        TASK_ENV,  # noqa: N803 -- Official RoboTwin callback signature.
        config: dict,
        model,
        st_seed: int,
        test_num: int = 100,
        video_size=None,
        instruction_type=None,
        skip_get_obs_within_replan: bool = False,  # noqa: FBT001, FBT002 -- Official callback signature.
    ):
        if test_num != args.episode_count:
            raise RuntimeError(
                f"official evaluator test_num={test_num} does not match " f"--episode-count={args.episode_count}"
            )
        clear_cache_freq = int(os.environ.get("OPENPI_CLEAR_CACHE_FREQ", "1"))
        if clear_cache_freq < 1:
            raise ValueError("OPENPI_CLEAR_CACHE_FREQ must be positive")
        config = dict(config)
        config["eval_mode"] = True
        # This loop does not create the upstream evaluator's ffmpeg recorder.
        config["eval_video_log"] = False
        config.pop("eval_video_save_dir", None)
        TASK_ENV.suc = 0
        TASK_ENV.test_num = 0

        for position, entry in enumerate(chunk):
            episode_index = int(entry["episode_index"])
            if episode_index in done_indices:
                continue
            raw_seed = int(entry["raw_seed"])
            progress_temp = progress_file.with_suffix(".tmp")
            progress_temp.write_text(json.dumps({"episode_index": episode_index, "raw_seed": raw_seed}))
            progress_temp.replace(progress_file)
            record = {
                "episode_index": episode_index,
                "raw_seed": raw_seed,
                "instruction": entry["instruction"],
                "started_at_unix_s": time.time(),
            }

            env_retries = 0
            while True:
                try:
                    TASK_ENV.setup_demo(now_ep_num=episode_index, seed=raw_seed, is_test=True, **config)
                    break
                except Exception:
                    traceback.print_exc()
                    env_retries += 1
                    with contextlib.suppress(Exception):
                        TASK_ENV.close_env(clear_cache=True)
                    if env_retries > args.env_init_retries:
                        break
            if env_retries > args.env_init_retries:
                record.update(state="env_failed", env_retries=env_retries)
                outcome["env_failed"] += 1
            else:
                _prime_rollout_state(TASK_ENV, task_name)
                TASK_ENV.set_instruction(instruction=entry["instruction"])
                succ = False
                pending_actions: deque = deque()
                infer_ms_list: list[float] = []
                num_inferences = 0
                while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
                    if not pending_actions:
                        observation = TASK_ENV.get_obs()
                        element = _build_policy_observation(observation, entry["instruction"])
                        t0 = time.perf_counter()
                        result = client.infer(element)
                        client_ms = (time.perf_counter() - t0) * 1000.0
                        num_inferences += 1
                        infer_ms_list.append(float(result.get("policy_timing", {}).get("infer_ms", client_ms)))
                        action_chunk = np.asarray(result["actions"])
                        n_exec = min(args.replan_steps, len(action_chunk))
                        for i in range(n_exec):
                            pending_actions.append(action_chunk[i])
                    action = pending_actions.popleft()
                    TASK_ENV.take_action(action, action_type="qpos")
                    if TASK_ENV.eval_success:
                        succ = True
                        break
                record.update(
                    state="evaluated",
                    success=bool(succ),
                    action_steps=int(TASK_ENV.take_action_cnt),
                    env_retries=env_retries,
                    num_inferences=num_inferences,
                    policy_infer_ms_mean=float(np.mean(infer_ms_list)) if infer_ms_list else None,
                )
                outcome["evaluated"] += 1
                outcome["successes"] += int(succ)
                if succ:
                    TASK_ENV.suc += 1

            TASK_ENV.test_num += 1
            record["wall_seconds"] = time.time() - record["started_at_unix_s"]
            episode_records.append_record(args.episodes_output, record)
            done_indices.add(episode_index)
            try:
                TASK_ENV.close_env(clear_cache=((position + 1) % clear_cache_freq == 0))
                if getattr(TASK_ENV, "render_freq", 0) and getattr(TASK_ENV, "viewer", None):
                    TASK_ENV.viewer.close()
            except Exception:
                traceback.print_exc()
            progress_file.unlink(missing_ok=True)
            print(
                f"FROZEN_EPISODE index={episode_index} raw_seed={raw_seed} "
                f"state={record['state']} success={record.get('success')} "
                f"progress={len(done_indices)}/{len(chunk)}",
                flush=True,
            )

        return st_seed, outcome["successes"]

    # The official main() would load its own model; use the policy created above.
    real_decorator = eval_policy.eval_function_decorator

    def decorator_without_model(policy_name: str, model_name: str):
        if model_name == "get_model":
            return lambda usr_args: None
        return real_decorator(policy_name, model_name)

    eval_policy.eval_function_decorator = decorator_without_model
    official_eval = eval_policy.eval_policy
    eval_policy.eval_policy = frozen_eval
    try:
        from official_evaluator import run_official_main

        run_official_main(eval_policy, user_config, args.episode_count)
    finally:
        eval_policy.eval_policy = official_eval
        eval_policy.eval_function_decorator = real_decorator

    print(f"FROZEN_EVAL_OUTCOME {json.dumps(outcome, sort_keys=True)}", flush=True)


if __name__ == "__main__":
    main()
