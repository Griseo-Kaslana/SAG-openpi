"""Measure pi0.5 visual, action, and overall latency from saved observations."""

import dataclasses
import json
import pathlib
import statistics

import jax
import numpy as np
import torch
import tyro

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared.cuda_latency_benchmark import run_cuda_paired_benchmark
from openpi.shared.latency_summary import write_summary
from openpi.shared.sag_coupling_randomness import DEFAULT_SAG_COUPLING_TOTAL_SEED
from openpi.shared.sag_coupling_randomness import derive_sag_coupling_streams
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config


@dataclasses.dataclass
class Args:
    checkpoint_dir: pathlib.Path = pathlib.Path("checkpoints/pi05_robotwin2_motus")
    input_dir: pathlib.Path = pathlib.Path("outputs/latency/robotwin/inputs")
    output_dir: pathlib.Path = pathlib.Path("outputs/latency/robotwin")
    methods: str = "base,sag_residual,sag_coupling"
    num_inference_steps: int = 10
    suites: str = (
        "click_bell_clean,hanging_mug_clean,hanging_mug_randomized,"
        "move_stapler_pad_clean,open_laptop_clean,open_microwave_randomized,"
        "put_object_cabinet_randomized,stack_blocks_two_clean,turn_switch_clean"
    )
    sag_coupling_window_size: int = 4
    sag_coupling_lambda: float = 0.10
    sag_coupling_stream_indices: tuple[int, ...] = (0,)
    sag_coupling_total_seed: int = DEFAULT_SAG_COUPLING_TOTAL_SEED
    sag_residual_threshold: float = 0.40
    sag_residual_window_size: int = 8
    sag_coupling_lambda_last_step: float | None = 0.01
    device: str = "cuda:0"
    warmup: int = 5
    iterations: int = 10


def _stats(values):
    values = [float(value) for value in values]
    return {
        "count": len(values),
        "mean_ms": statistics.fmean(values) if values else 0.0,
        "std_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
        "samples_ms": values,
    }


def _overall_metrics(result):
    return {
        "cuda_event_ms": _stats(result.overall.cuda_event_samples_ms),
        "host_synchronized_ms": _stats(result.overall.host_synchronized_samples_ms),
    }


def _stage_metrics(result, name):
    return {"cuda_event_ms": _stats(result.stage_samples_ms[name])}


def _metrics(result):
    return {
        "visual": _stage_metrics(result, "visual"),
        "action": _stage_metrics(result, "action"),
        "overall": _overall_metrics(result),
    }


def _pooled_metrics(results):
    return {
        "visual": {
            "cuda_event_ms": _stats([sample for result in results for sample in result.stage_samples_ms["visual"]])
        },
        "action": {
            "cuda_event_ms": _stats([sample for result in results for sample in result.stage_samples_ms["action"]])
        },
        "overall": {
            "cuda_event_ms": _stats([sample for result in results for sample in result.overall.cuda_event_samples_ms]),
            "host_synchronized_ms": _stats(
                [sample for result in results for sample in result.overall.host_synchronized_samples_ms]
            ),
        },
    }


def _print_metrics(prefix, metrics):
    visual = metrics["visual"]["cuda_event_ms"]
    action = metrics["action"]["cuda_event_ms"]
    overall = metrics["overall"]["cuda_event_ms"]
    host = metrics["overall"]["host_synchronized_ms"]
    print(
        f"{prefix}: Visual={visual['mean_ms']:.3f} +/- {visual['std_ms']:.3f} ms, "
        f"Action={action['mean_ms']:.3f} +/- {action['std_ms']:.3f} ms, "
        f"Overall={overall['mean_ms']:.3f} +/- {overall['std_ms']:.3f} ms, "
        f"Host Overall={host['mean_ms']:.3f} +/- {host['std_ms']:.3f} ms",
        flush=True,
    )


def main(args: Args) -> None:
    if args.warmup < 0 or args.iterations < 1 or args.num_inference_steps < 1:
        raise ValueError("warmup must be nonnegative, iterations and integration steps must be positive")
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    if not methods or set(methods) - {"base", "sag_residual", "sag_coupling"}:
        raise ValueError("Choose base, sag_residual, or sag_coupling")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    data_config = _config.get_config("pi05_robotwin").data.create(
        _config.get_config("pi05_robotwin").assets_dirs,
        _config.get_config("pi05_robotwin").model,
    )
    if data_config.asset_id is None:
        raise ValueError("The PI0.5 RoboTwin config must provide an asset id")
    norm_stats = _checkpoints.load_norm_stats(args.checkpoint_dir / "assets", data_config.asset_id)
    input_transform = _transforms.compose(
        [
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    suites = args.suites.split(",")
    summary = {}

    config = _config.get_config("pi05_robotwin")
    config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, pytorch_compile_mode=None),
    )
    model = config.model.load_pytorch(config, str(args.checkpoint_dir / "model.safetensors"))
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    model = model.to(device).eval()

    for method in methods:
        method_results = []

        for suite in suites:
            input_matches = sorted(args.input_dir.glob(f"pi05_robotwin_{suite}.pt"))
            if len(input_matches) != 1:
                raise ValueError(f"Expected one input for {suite}, got {input_matches}")
            input_path = input_matches[0]
            artifact = torch.load(input_path, map_location="cpu", weights_only=True)
            raw_observation = jax.tree.map(
                lambda x: np.asarray(x) if isinstance(x, torch.Tensor) else x,
                artifact["raw_observation"],
            )
            model_inputs = input_transform(raw_observation)
            model_inputs = jax.tree.map(lambda x: torch.as_tensor(np.asarray(x)), model_inputs)
            batched_inputs = jax.tree.map(lambda x: x[None, ...], model_inputs)
            observation = _model.Observation.from_dict(batched_inputs)
            observation = jax.tree.map(lambda x: x.to(device), observation)
            prepared_inputs = model.prepare_inference_inputs(observation)
            metadata = artifact["metadata"]
            coupling_streams = (
                derive_sag_coupling_streams(
                    metadata=metadata,
                    total_seed=args.sag_coupling_total_seed,
                    stream_indices=args.sag_coupling_stream_indices,
                )
                if method == "sag_coupling"
                else (None,)
            )
            stream_results = []
            stream_records = []
            last_output = None
            for random_stream in coupling_streams:
                stream_last_output = None

                def run_overall(
                    stage_span,
                    *,
                    model=model,
                    observation=observation,
                    prepared_inputs=prepared_inputs,
                    method=method,
                    random_stream=random_stream,
                ):
                    nonlocal stream_last_output
                    result = model.sample_actions(
                        device,
                        observation,
                        num_steps=args.num_inference_steps,
                        initial_noise_seed=42,
                        prepared_inputs=prepared_inputs,
                        action_infer_mode=method,
                        sag_coupling_lambda=args.sag_coupling_lambda,
                        sag_coupling_window_size=args.sag_coupling_window_size,
                        sag_coupling_lambda_last_step=args.sag_coupling_lambda_last_step,
                        sag_coupling_reuse_rejected_clean_action=True,
                        sag_coupling_process_noise_seed=(
                            None if random_stream is None else random_stream.process_noise_seed
                        ),
                        sag_coupling_acceptance_seed=(None if random_stream is None else random_stream.acceptance_seed),
                        sag_residual_threshold=args.sag_residual_threshold,
                        sag_residual_window_size=args.sag_residual_window_size,
                        stage_span=stage_span,
                    )
                    with stage_span("action"):
                        action = result[0].detach().to(device="cpu", dtype=torch.float32)
                    stream_last_output = {"action": action, "sampler_stats": model.last_sampling_stats}
                    return stream_last_output

                paired_result = run_cuda_paired_benchmark(
                    run_overall,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    stage_names=("visual", "action"),
                    after_measurement=lambda _result: None,
                )
                if stream_last_output is None:
                    raise RuntimeError("The benchmark did not produce an action")
                action = stream_last_output["action"]
                if tuple(action.shape) != (config.model.action_horizon, config.model.action_dim):
                    raise ValueError(f"Unexpected action shape: {tuple(action.shape)}")
                if not bool(torch.isfinite(action).all().item()):
                    raise ValueError("The benchmark produced non-finite actions")
                stream_results.append(paired_result)
                stream_records.append(
                    {
                        "stream_index": None if random_stream is None else random_stream.stream_index,
                        "process_noise_seed": (None if random_stream is None else random_stream.process_noise_seed),
                        "acceptance_seed": None if random_stream is None else random_stream.acceptance_seed,
                        "metrics": _metrics(paired_result),
                        "sampler_stats": stream_last_output["sampler_stats"],
                    }
                )
                last_output = stream_last_output

            metrics = _pooled_metrics(stream_results)
            record = {
                "method": method,
                "input": suite,
                "metadata": metadata,
                "protocol": {
                    "warmup": args.warmup,
                    "iterations": args.iterations,
                    "num_inference_steps": args.num_inference_steps,
                    "initial_noise_seed": 42,
                    "sag_coupling_window_size": args.sag_coupling_window_size,
                    "sag_coupling_lambda": args.sag_coupling_lambda,
                    "sag_coupling_stream_indices": [
                        stream.stream_index for stream in coupling_streams if stream is not None
                    ],
                    "sag_coupling_total_seed": args.sag_coupling_total_seed,
                    "sag_residual_threshold": args.sag_residual_threshold,
                    "sag_residual_window_size": args.sag_residual_window_size,
                    "sag_coupling_lambda_last_step": args.sag_coupling_lambda_last_step,
                    "initial_noise_included_in_action_latency": True,
                    "text_encoding_included": False,
                    "image_preprocessing_included": False,
                    "device": str(device),
                    "precision": "bfloat16",
                    "compile": False,
                },
                "metrics": metrics,
                "sampler_stats": last_output["sampler_stats"],
                "stream_runs": stream_records,
            }
            output_path = args.output_dir / method / f"{suite}.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            _print_metrics(f"{method}/{suite}", metrics)
            method_results.extend(stream_results)

        pooled = _pooled_metrics(method_results)
        summary[method] = pooled
        _print_metrics(f"{method}/pooled", pooled)

    write_summary(args.output_dir, summary)


if __name__ == "__main__":
    main(tyro.cli(Args))
