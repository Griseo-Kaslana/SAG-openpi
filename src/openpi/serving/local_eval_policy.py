"""Load the same checkpoint policy used by the websocket server for local evaluation."""

import pathlib
import sys


def create_local_eval_policy(
    *,
    benchmark: str,
    checkpoint_dir: str,
    action_infer_mode: str = "base",
    num_inference_steps: int = 10,
    sample_options: dict | None = None,
):
    if benchmark not in {"libero", "robotwin"}:
        raise ValueError(f"Unsupported benchmark: {benchmark}")
    if action_infer_mode not in {"base", "sag_residual", "sag_coupling"}:
        raise ValueError(f"Unsupported inference mode: {action_infer_mode}")

    repo_root = pathlib.Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.serve_policy import Args
    from scripts.serve_policy import Checkpoint
    from scripts.serve_policy import create_policy

    checkpoint_path = pathlib.Path(checkpoint_dir).expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = repo_root / checkpoint_path

    options = {
        "sag_residual_threshold": 0.40,
        "sag_residual_window_size": 4 if benchmark == "libero" else 8,
        "sag_coupling_lambda": 0.1,
        "sag_coupling_window_size": 4,
        "sag_coupling_lambda_last_step": None if benchmark == "libero" else 0.01,
    }
    for name, value in (sample_options or {}).items():
        if name not in options:
            raise ValueError(f"Unsupported sampling option: {name}")
        options[name] = value
    args = Args(
        policy=Checkpoint(
            config="pi05_libero" if benchmark == "libero" else "pi05_robotwin",
            dir=str(checkpoint_path),
        ),
        action_infer_mode=action_infer_mode,
        num_inference_steps=num_inference_steps,
        disable_pytorch_compile=True,
        **options,
    )
    return create_policy(args)
