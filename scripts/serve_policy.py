import dataclasses
import enum
import logging
import socket

import tyro

from openpi.models import model as _model
from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA_SIM = "aloha_sim"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    host: str = "0.0.0.0"
    # Record the policy's behavior for debugging.
    record: bool = False

    # Number of flow-matching Euler integration steps.
    num_inference_steps: int = 10

    # Flow-matching inference mode.
    action_infer_mode: str = "base"
    # Gaussian noise strength for SAG-Coupling.
    sag_coupling_lambda: float = 0.10
    # Number of denoising steps proposed per SAG-Coupling window.
    sag_coupling_window_size: int = 4
    # Optional separate noise strength for the last integration step.
    sag_coupling_lambda_last_step: float | None = None
    # Reuse the verified clean action after a rejected proposal.
    sag_coupling_reuse_rejected_clean_action: bool = True
    # Maximum accepted local Euler residual for SAG-Residual.
    sag_residual_threshold: float = 0.40
    # Number of denoising steps proposed per SAG-Residual window.
    sag_residual_window_size: int = 4

    # Disable torch.compile for fair comparisons with the eager speculative samplers.
    disable_pytorch_compile: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def _sample_kwargs(args: Args, model_config: _model.BaseModelConfig) -> dict:
    if args.action_infer_mode not in {"base", "sag_residual", "sag_coupling"}:
        raise ValueError(f"Unsupported inference mode: {args.action_infer_mode}")
    if model_config.model_type == _model.ModelType.PI0_FAST:
        if args.action_infer_mode != "base":
            raise ValueError("SAG sampling is not supported for pi0-FAST.")
        # FAST uses autoregressive decoding, not flow integration steps.
        return {}
    kwargs = {"num_steps": args.num_inference_steps}
    if args.action_infer_mode == "base":
        return kwargs
    return {
        **kwargs,
        "action_infer_mode": args.action_infer_mode,
        "sag_coupling_lambda": args.sag_coupling_lambda,
        "sag_coupling_window_size": args.sag_coupling_window_size,
        "sag_coupling_lambda_last_step": args.sag_coupling_lambda_last_step,
        "sag_coupling_reuse_rejected_clean_action": args.sag_coupling_reuse_rejected_clean_action,
        "sag_residual_threshold": args.sag_residual_threshold,
        "sag_residual_window_size": args.sag_residual_window_size,
    }


def _train_config_with_options(args: Args, config_name: str) -> _config.TrainConfig:
    train_config = _config.get_config(config_name)
    if args.disable_pytorch_compile and train_config.model.model_type != _model.ModelType.PI0_FAST:
        train_config = dataclasses.replace(
            train_config,
            model=dataclasses.replace(train_config.model, pytorch_compile_mode=None),
        )
    return train_config


def create_default_policy(args: Args) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(args.env):
        train_config = _train_config_with_options(args, checkpoint.config)
        return _policy_config.create_trained_policy(
            train_config,
            checkpoint.dir,
            default_prompt=args.default_prompt,
            sample_kwargs=_sample_kwargs(args, train_config.model),
        )
    raise ValueError(f"Unsupported environment mode: {args.env}")


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            train_config = _train_config_with_options(args, args.policy.config)
            return _policy_config.create_trained_policy(
                train_config,
                args.policy.dir,
                default_prompt=args.default_prompt,
                sample_kwargs=_sample_kwargs(args, train_config.model),
            )
        case Default():
            return create_default_policy(args)


def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
