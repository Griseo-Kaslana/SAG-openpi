import pathlib
import sys
import types
from unittest import mock

import pytest

from openpi.serving.local_eval_policy import create_local_eval_policy


@pytest.mark.parametrize(
    ("benchmark", "mode", "window", "last_step", "config"),
    [
        ("libero", "sag_residual", 4, None, "pi05_libero"),
        ("robotwin", "sag_coupling", 8, 0.01, "pi05_robotwin"),
    ],
)
def test_local_eval_uses_server_policy_settings(benchmark, mode, window, last_step, config):
    server = types.ModuleType("scripts.serve_policy")
    server.Args = lambda **kwargs: types.SimpleNamespace(**kwargs)
    server.Checkpoint = lambda **kwargs: types.SimpleNamespace(**kwargs)
    server.create_policy = mock.Mock(return_value=object())
    scripts = types.ModuleType("scripts")
    scripts.__path__ = []
    with mock.patch.dict(sys.modules, {"scripts": scripts, "scripts.serve_policy": server}):
        policy = create_local_eval_policy(
            benchmark=benchmark,
            checkpoint_dir="checkpoints/test",
            action_infer_mode=mode,
        )

    args = server.create_policy.call_args.args[0]
    assert policy is server.create_policy.return_value
    assert args.policy.config == config
    assert pathlib.Path(args.policy.dir).is_absolute()
    assert pathlib.Path(args.policy.dir).parts[-2:] == ("checkpoints", "test")
    assert args.action_infer_mode == mode
    assert args.num_inference_steps == 10
    assert args.disable_pytorch_compile is True
    assert args.sag_residual_window_size == window
    assert args.sag_coupling_lambda_last_step == last_step


def test_local_eval_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unsupported inference mode"):
        create_local_eval_policy(benchmark="libero", checkpoint_dir="unused", action_infer_mode="unknown")
