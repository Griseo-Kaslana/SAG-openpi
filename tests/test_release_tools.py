"""CPU checks for evaluation bookkeeping and public entry points."""

import ast
import contextlib
import csv
import dataclasses
import enum
import importlib.util
import json
import logging
from pathlib import Path
import statistics
import sys
import types
from unittest import mock
import warnings

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages/openpi-client/src"))
from openpi_client import episode_records  # noqa: E402
from openpi_client import libero_config  # noqa: E402
from openpi_client import libero_results  # noqa: E402


def load_file(relative):
    name = "release_test_" + Path(relative).stem
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_definitions(relative, names, **namespace):
    """Load pure helpers without importing the simulator or model weights."""
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name in names]
    assert len(selected) == len(names)
    namespace = {
        "__name__": __name__,
        "Path": Path,
        "pathlib": __import__("pathlib"),
        "json": json,
        "dataclasses": dataclasses,
        "episode_records": episode_records,
        **namespace,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), relative, "exec"), namespace)
    return types.SimpleNamespace(**namespace)


def write_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def test_plus_worker_default_manifest_resumes_published_tasks(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(ROOT)
    records = []
    for line in (ROOT / "tasks.txt").read_text().splitlines():
        if line.strip():
            suite, task_id = line.split(",", 1)
            records.append({"task_suite": suite, "task_id": int(task_id), "episode_idx": 0, "success": True})
    assert records
    output = tmp_path / "results.jsonl"
    write_records(output, records)
    worker = load_definitions(
        "examples/libero_plus/eval_worker.py",
        ["Args", "_load_completed", "main"],
        logging=logging,
    )
    # Use the public defaults without --tasks-file. A completed run should
    # resume without starting either the model or the simulator.
    with caplog.at_level(logging.INFO):
        worker.main(worker.Args(output_file=output))
    assert "All assigned tasks are already complete" in caplog.text


def test_plus_resume_survives_worker_redistribution(tmp_path):
    output = tmp_path / "results"
    record = {"task_suite": "libero_goal", "task_id": 4, "episode_idx": 0, "success": True}
    write_records(output / "worker_07.jsonl", [record])
    write_records(output / "libero_spatial_task2.jsonl", [dict(record, task_suite="libero_spatial", task_id=2)])
    manifest = tmp_path / "worker_00.txt"
    manifest.write_text("libero_goal,4\nlibero_spatial,2\n")
    worker = load_definitions(
        "examples/libero_plus/eval_worker.py",
        ["main"],
        Args=types.SimpleNamespace,
        libero_results=libero_results,
        logging=logging,
    )
    # No model or simulator is available in this namespace. Completed tasks must
    # be skipped before either is constructed, independent of worker assignment.
    worker.main(types.SimpleNamespace(output_dir=output, output_file=Path("results.jsonl"), tasks_file=manifest))
    assert len(libero_results.read_results(output)) == 2


def test_plus_worker_writes_task_journals_and_skips_them_on_resume(tmp_path):
    import io
    import time

    import numpy as np

    launches = []

    class Environment:
        def reset(self):
            pass

        def set_init_state(self, state):
            return {}

        def close(self):
            pass

    suite = types.SimpleNamespace(get_task=lambda task_id: types.SimpleNamespace(language=f"task {task_id}"))
    worker = load_definitions(
        "examples/libero_plus/eval_worker.py",
        ["main", "_append_record"],
        Args=types.SimpleNamespace,
        libero_results=libero_results,
        logging=logging,
        contextlib=contextlib,
        io=io,
        time=time,
        collections=__import__("collections"),
        np=np,
        benchmark=types.SimpleNamespace(get_benchmark_dict=lambda: {"libero_goal": lambda: suite}),
        _websocket_client_policy=types.SimpleNamespace(WebsocketClientPolicy=lambda *args: launches.append(args)),
        get_task_init_states=lambda *args: [0],
        derive_episode_seed=lambda *args: 42,
        apply_plus_seed=lambda *args: None,
        _get_plus_env=lambda task, *args: (Environment(), task.language),
        _max_steps=lambda *args: 0,
    )
    manifest = tmp_path / "tasks.txt"
    manifest.write_text("libero_goal,2\nlibero_goal,4\n")
    args = types.SimpleNamespace(
        output_dir=tmp_path / "results",
        output_file=Path("results.jsonl"),
        tasks_file=manifest,
        local_policy=False,
        host="localhost",
        port=8000,
        seed=42,
        num_steps_wait=0,
    )
    worker.main(args)
    assert sorted(path.name for path in args.output_dir.glob("*.jsonl")) == [
        "libero_goal_task2.jsonl",
        "libero_goal_task4.jsonl",
    ]
    # A different shard can pick up the same tasks without another policy connection.
    manifest.write_text("libero_goal,4\nlibero_goal,2\n")
    worker.main(args)
    assert launches == [("localhost", 8000)]
    assert len(libero_results.read_results(args.output_dir)) == 2


@pytest.mark.parametrize("conflict", [None, "success", "episode_seed", "task_description"])
def test_plus_duplicates_are_not_selected_by_worker_name(tmp_path, conflict):
    record = {
        "task_suite": "libero_goal",
        "task_id": 4,
        "episode_idx": 0,
        "success": True,
        "episode_seed": 42,
        "task_description": "pick up the cup",
    }
    write_records(tmp_path / "worker_07.jsonl", [record])
    other = dict(record, wall_ms=20)
    if conflict:
        other[conflict] = {"success": False, "episode_seed": 99, "task_description": "different task"}[conflict]
    write_records(tmp_path / "libero_goal_task4.jsonl", [other])
    summary = load_file("scripts/summarize_libero_plus_eval.py")
    if conflict:
        with pytest.raises(ValueError, match="Conflicting results"):
            summary._load_records(tmp_path)
    else:
        assert len(summary._load_records(tmp_path)) == 1


@pytest.mark.parametrize("existing", [False, True])
def test_robotwin_latency_prepares_only_selected_scene(tmp_path, monkeypatch, existing):
    capture = load_file("examples/robotwin/capture_latency_inputs.py")
    evaluation = tmp_path / "evaluation"
    cache = tmp_path / "latency-seeds"
    entry = {"episode_index": 0, "raw_seed": 4300005, "instruction": "press the bell"}
    payload = {
        "task_name": "click_bell",
        "task_config": "demo_clean",
        "seed_arg": 42,
        "instruction_type": "unseen",
        "target_count": 1,
        "episodes": [entry],
    }
    commands = []

    def prepare(command, *, check):
        assert check
        commands.append(command)
        assert command[command.index("--tasks") + 1] == "click_bell"
        assert command[command.index("--settings") + 1] == "clean"
        assert command[command.index("--episode-count") + 1] == "1"
        assert command[command.index("--output-dir") + 1] == str(cache)
        cache.mkdir()
        (cache / "click_bell_clean.json").write_text(json.dumps(payload))

    if existing:
        evaluation.mkdir()
        # The full evaluation cache keeps all 100 entries and is not rewritten.
        (evaluation / "click_bell_clean.json").write_text(
            json.dumps(dict(payload, target_count=100, episodes=[entry] * 100))
        )
    monkeypatch.setattr(capture.subprocess, "run", prepare)
    assert capture._seed_entry(evaluation, cache, tmp_path, "click_bell_clean") == entry
    assert len(commands) == (0 if existing else 1)
    assert evaluation.exists() == existing


def test_robotwin_latency_rejects_incompatible_seed_list(tmp_path, monkeypatch):
    capture = load_file("examples/robotwin/capture_latency_inputs.py")
    (tmp_path / "click_bell_clean.json").write_text(json.dumps({"seed_arg": 7}))
    monkeypatch.setattr(capture.subprocess, "run", lambda *a, **kw: pytest.fail("Do not replace incompatible records"))
    with pytest.raises(ValueError, match="Seed settings differ"):
        capture._seed_entry(tmp_path, tmp_path / "cache", tmp_path, "click_bell_clean")


@pytest.mark.parametrize("init_fails", [False, True])
def test_latency_capture_preserves_observation_and_restores_hooks(init_fails):
    capture = load_file("examples/robotwin/capture_latency_inputs.py")
    observation = {"joint_action": {"vector": [1, 2]}}

    class Environment:
        def setup_demo(self, **config):
            assert config["eval_mode"] is True
            assert config["eval_video_log"] is False
            if init_fails:
                raise ValueError("initialization failed")

        def set_instruction(self, instruction):
            assert instruction == "press the bell"

        def get_obs(self):
            return observation

        def close_env(self, **kwargs):
            raise RuntimeError("cleanup failed")

    official_callback = object()
    decorator = object()
    official = types.SimpleNamespace(eval_policy=official_callback, eval_function_decorator=decorator)
    official.main = lambda config: official.eval_policy("click_bell", Environment(), config, None, 4300000)
    entry = {"episode_index": 0, "raw_seed": 4300000, "instruction": "press the bell"}
    if init_fails:
        with pytest.raises(ValueError, match="initialization failed"):
            capture._capture_scene(official, {}, entry)
    else:
        result = capture._capture_scene(official, {}, entry)
        assert result == observation
        assert result is not observation
    assert official.eval_policy is official_callback
    assert official.eval_function_decorator is decorator


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_official_numpy_initial_states_with_restricted_torch_load(tmp_path, dtype):
    import pickle

    import numpy as np
    from openpi_client.libero_initial_states import get_task_init_states
    import torch

    states = np.arange(24, dtype=dtype).reshape(3, 8)
    path = tmp_path / "task.pruned_init"
    torch.save(states, path)

    class Suite:
        def get_task_init_states(self, task_id):
            assert task_id == 2
            # Explicitly exercise PyTorch 2.6+'s default on older test installs too.
            return torch.load(path, weights_only=True)[1:]

    with pytest.raises(pickle.UnpicklingError):
        Suite().get_task_init_states(2)
    np.testing.assert_array_equal(get_task_init_states(Suite(), 2), states[1:])
    # The compatibility allowance must not leak into later loads.
    with pytest.raises(pickle.UnpicklingError):
        Suite().get_task_init_states(2)


def test_initial_states_keep_legacy_torch_path(monkeypatch):
    from openpi_client.libero_initial_states import get_task_init_states
    import torch

    monkeypatch.delattr(torch.serialization, "safe_globals")
    suite = types.SimpleNamespace(get_task_init_states=lambda task_id: (task_id, "original state"))
    assert get_task_init_states(suite, 3) == (3, "original state")


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        ("", ["adjust_bottle_clean", "click_bell_clean"]),
        ("all", ["adjust_bottle_clean", "click_bell_clean"]),
        ("click_bell", ["click_bell_clean"]),
    ],
)
def test_robotwin_launcher_all_and_subset_task_selection(tmp_path, monkeypatch, selection, expected):
    script = (ROOT / "scripts/run_robotwin_eval.sh").read_text()
    code = script.split("\"${SETTINGS:-clean,randomized}\" <<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    for task in ("adjust_bottle", "click_bell"):
        (tmp_path / f"{task}_clean.json").write_text(json.dumps({"episodes": [{}]}))
    manifest = tmp_path / "tasks.txt"
    monkeypatch.setattr(sys, "argv", ["-", str(tmp_path), "1", str(manifest), selection, "clean"])
    monkeypatch.delenv("CHUNK_EPISODES", raising=False)
    exec(compile(code, "robotwin_launcher_task_selection", "exec"), {})
    assert manifest.read_text().splitlines() == [f"{task},0,1" for task in expected]


def test_public_policy_rejects_removed_serial_mode():
    local = load_file("src/openpi/serving/local_eval_policy.py")
    with pytest.raises(ValueError, match="Unsupported inference mode"):
        local.create_local_eval_policy(
            benchmark="libero", checkpoint_dir="unused", action_infer_mode="sag_coupling_serial"
        )
    server = load_definitions(
        "scripts/serve_policy.py",
        ["_sample_kwargs"],
        Args=types.SimpleNamespace,
        _model=types.SimpleNamespace(BaseModelConfig=object),
    )
    with pytest.raises(ValueError, match="Unsupported inference mode"):
        server._sample_kwargs(types.SimpleNamespace(action_infer_mode="sag_coupling_serial"), None)


@pytest.fixture
def policy_server():
    model_types = load_definitions("src/openpi/models/model.py", ["ModelType"], enum=enum).ModelType
    registry = {}
    factory = mock.Mock(return_value="policy")
    server = load_definitions(
        "scripts/serve_policy.py",
        [
            "EnvMode",
            "Checkpoint",
            "Default",
            "Args",
            "_sample_kwargs",
            "_train_config_with_options",
            "create_default_policy",
            "create_policy",
        ],
        enum=enum,
        _model=types.SimpleNamespace(BaseModelConfig=object, ModelType=model_types),
        _config=types.SimpleNamespace(TrainConfig=object, get_config=registry.__getitem__),
        _policy=types.SimpleNamespace(Policy=object),
        _policy_config=types.SimpleNamespace(create_trained_policy=factory),
        DEFAULT_CHECKPOINT={},
    )
    return server, model_types, registry, factory


def test_default_server_keeps_flow_step_override(policy_server):
    server, model_types, registry, factory = policy_server
    registry["test"] = types.SimpleNamespace(model=types.SimpleNamespace(model_type=model_types.PI05))
    server.DEFAULT_CHECKPOINT[server.EnvMode.LIBERO] = server.Checkpoint(config="test", dir="checkpoint")
    assert server.create_policy(server.Args(env=server.EnvMode.LIBERO, num_inference_steps=20)) == "policy"
    factory.assert_called_once_with(
        registry["test"], "checkpoint", default_prompt=None, sample_kwargs={"num_steps": 20}
    )


@pytest.mark.parametrize("disable_compile", [False, True])
@pytest.mark.parametrize(
    ("model_name", "mode"),
    [("PI0_FAST", "base"), ("PI0", "base"), ("PI05", "base"), ("PI05", "sag_residual"), ("PI05", "sag_coupling")],
)
def test_checkpoint_server_preserves_model_sampling_contract(policy_server, model_name, mode, disable_compile):
    server, model_types, registry, factory = policy_server
    fields = [("model_type", object)]
    if model_name != "PI0_FAST":
        fields.append(("pytorch_compile_mode", object, "max-autotune"))
    model_class = dataclasses.make_dataclass("ModelConfig", fields, frozen=True)
    model_config = model_class(getattr(model_types, model_name))
    config_class = dataclasses.make_dataclass("TrainConfig", [("model", object)], frozen=True)
    registry["test"] = config_class(model_config)
    args = server.Args(
        policy=server.Checkpoint(config="test", dir="checkpoint"),
        action_infer_mode=mode,
        num_inference_steps=20,
        disable_pytorch_compile=disable_compile,
        sag_residual_window_size=8,
        sag_residual_threshold=0.2,
        sag_coupling_lambda_last_step=0.01,
    )

    assert server.create_policy(args) == "policy"
    train_config = factory.call_args.args[0]
    sampling = factory.call_args.kwargs["sample_kwargs"]
    if model_name == "PI0_FAST":
        # Check the actual upstream FAST call signature without loading weights.
        tree = ast.parse((ROOT / "src/openpi/models/pi0_fast.py").read_text())
        model = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Pi0FAST")
        sample = next(
            node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == "sample_actions"
        )
        sample.decorator_list = []
        sample.returns = None
        for arg in sample.args.args + sample.args.kwonlyargs:
            arg.annotation = None
        sample.body = [ast.Pass()]
        namespace = {}
        exec(
            compile(ast.fix_missing_locations(ast.Module(body=[sample], type_ignores=[])), "pi0_fast.py", "exec"),
            namespace,
        )
        namespace["sample_actions"](None, None, None, **sampling)
        assert sampling == {}
        assert train_config is registry["test"]
    else:
        assert sampling["num_steps"] == 20
        assert train_config.model.pytorch_compile_mode == (None if disable_compile else "max-autotune")
        assert registry["test"].model.pytorch_compile_mode == "max-autotune"
        if mode == "base":
            assert sampling == {"num_steps": 20}
        else:
            assert sampling["action_infer_mode"] == mode
            assert sampling["sag_residual_window_size"] == 8
            assert sampling["sag_residual_threshold"] == 0.2
            assert sampling["sag_coupling_lambda_last_step"] == 0.01


@pytest.mark.parametrize("mode", ["sag_residual", "sag_coupling"])
def test_fast_server_rejects_speculation_before_loading_weights(policy_server, mode):
    server, model_types, registry, factory = policy_server
    registry["test"] = types.SimpleNamespace(model=types.SimpleNamespace(model_type=model_types.PI0_FAST))
    args = server.Args(policy=server.Checkpoint(config="test", dir="checkpoint"), action_infer_mode=mode)
    with pytest.raises(ValueError, match="not supported for pi0-FAST"):
        server.create_policy(args)
    factory.assert_not_called()


def test_libero_resume_distinguishes_tasks_and_suites(tmp_path):
    worker = load_definitions("examples/libero/eval_worker.py", ["_load_completed"])
    path = tmp_path / "episodes.jsonl"
    write_records(
        path,
        [
            {"task_suite": "libero_spatial", "task_id": 0, "episode_idx": 0},
            {"task_suite": "libero_goal", "task_id": 3, "episode_idx": 0},
        ],
    )
    done = worker._load_completed(path)
    assert ("libero_spatial", 0, 0) in done
    assert ("libero_spatial", 1, 0) not in done
    assert ("libero_goal", 3, 0) in done


def test_robotwin_resume_retains_excluded_records(tmp_path):
    worker = load_definitions("examples/robotwin/eval_worker.py", ["_load_done_indices"])
    helper = load_file("scripts/robotwin_first_missing.py")
    path = tmp_path / "episodes.jsonl"
    write_records(
        path,
        [{"episode_index": i, "state": state} for i, state in enumerate(["evaluated", "env_failed", "timeout_failed"])],
    )
    assert worker._load_done_indices(path) == {0, 1, 2}
    assert helper._evaluated_indices(path) == {0, 1, 2}


@pytest.mark.parametrize("benchmark", ["libero", "libero_plus"])
def test_libero_resume_repairs_only_incomplete_tail(tmp_path, benchmark):
    worker = load_definitions(f"examples/{benchmark}/eval_worker.py", ["_load_completed", "_append_record"])
    path = tmp_path / "episodes.jsonl"
    first = {"task_suite": "libero_goal", "task_id": 2, "episode_idx": 0}
    path.write_text(json.dumps(first) + '\n{"episode_idx":')
    with pytest.warns(RuntimeWarning, match="unfinished"):
        assert worker._load_completed(path) == {("libero_goal", 2, 0)}
    worker._append_record(path, dict(first, episode_idx=1))
    assert worker._load_completed(path) == {("libero_goal", 2, 0), ("libero_goal", 2, 1)}
    assert len(path.read_text().splitlines()) == 2


@pytest.mark.parametrize("tail", [b'{"text":', b'{"text":"\xe4\xb8', b'{"episode_index":1}'])
def test_journal_append_recovers_tail_without_losing_complete_records(tmp_path, tail):
    path = tmp_path / "episodes.jsonl"
    path.write_bytes(b'{"episode_index":0}\n' + tail)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        episode_records.append_record(path, {"episode_index": 2})
    expected = [0, 1, 2] if tail.endswith(b"}") else [0, 2]
    assert [r["episode_index"] for r in episode_records.read_records(path)] == expected


@pytest.mark.parametrize("broken", [b"broken\n", b'broken\n{"episode_index":1}\n'])
def test_journal_rejects_completed_corruption_without_modifying_file(tmp_path, broken):
    path = tmp_path / "episodes.jsonl"
    original = b'{"episode_index":0}\n' + broken
    path.write_bytes(original)
    with pytest.raises(ValueError, match="Invalid episode record"):
        episode_records.append_record(path, {"episode_index": 2})
    assert path.read_bytes() == original


def test_journal_serializes_parallel_appends(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "episodes.jsonl"
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: episode_records.append_record(path, {"episode_index": i}), range(20)))
    assert sorted(r["episode_index"] for r in episode_records.read_records(path)) == list(range(20))


def test_robotwin_watchdog_and_resume_accept_partial_tail(tmp_path):
    worker = load_definitions("examples/robotwin/eval_worker.py", ["_load_done_indices"])
    helper = load_file("scripts/robotwin_first_missing.py")
    marker = load_file("scripts/robotwin_mark_timeout.py")
    summary = load_file("scripts/summarize_robotwin_eval.py")
    path = tmp_path / "episodes.jsonl"
    first = {"episode_index": 0, "raw_seed": 4300000, "state": "evaluated", "success": True}
    path.write_text(json.dumps(first) + '\n{"episode_index":1')
    assert helper._evaluated_indices(path) == {0}
    assert summary._load_latest_records(path) == {0: first}
    with pytest.warns(RuntimeWarning, match="unfinished"):
        marker.mark_timeout(path, 1, 4300001)
    marker.mark_timeout(path, 0, 4300000)
    assert worker._load_done_indices(path) == {0, 1}
    records = episode_records.read_records(path)
    assert records[0] == first
    assert records[1]["state"] == "timeout_failed"


@pytest.mark.parametrize("benchmark", ["libero", "libero-plus"])
def test_libero_config_is_ready_before_first_import(tmp_path, monkeypatch, benchmark):
    source = tmp_path / "installed" / "libero"
    benchmark_root = source / "libero"
    benchmark_root.mkdir(parents=True)
    (benchmark_root / "__init__.py").touch()
    monkeypatch.setattr(
        libero_config.importlib.util,
        "find_spec",
        lambda _: types.SimpleNamespace(submodule_search_locations=[str(source)]),
    )
    monkeypatch.delenv("LIBERO_CONFIG_PATH", raising=False)
    target = tmp_path / ".runtime" / benchmark
    config = libero_config.ensure_libero_config(target)
    paths = json.loads(config.read_text())
    assert paths["benchmark_root"] == str(benchmark_root)
    assert paths["init_states"] == str(benchmark_root / "init_files")
    assert __import__("os").environ["LIBERO_CONFIG_PATH"] == str(target)
    custom = "benchmark_root: /custom/assets\ndatasets: /custom/datasets\n"
    config.write_text(custom)
    assert libero_config.ensure_libero_config(tmp_path / "other") == config
    assert config.read_text() == custom


def test_libero_config_parallel_first_start(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    source = tmp_path / "installed" / "libero"
    (source / "libero").mkdir(parents=True)
    (source / "libero/__init__.py").touch()
    monkeypatch.setattr(
        libero_config.importlib.util,
        "find_spec",
        lambda _: types.SimpleNamespace(submodule_search_locations=[str(source)]),
    )
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path / "config"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda _: libero_config.ensure_libero_config(tmp_path / "unused"), range(8)))
    assert len(set(paths)) == 1
    assert len(json.loads(paths[0].read_text())) == 5


def test_capture_uses_robotwin_evaluation_scene(tmp_path):
    import copy

    tree = ast.parse((ROOT / "examples/robotwin/capture_latency_inputs.py").read_text())
    capture = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "capture_eval")
    observed = {}
    environment = types.SimpleNamespace(
        setup_demo=lambda **kwargs: observed.update(kwargs),
        set_instruction=lambda **kwargs: None,
        get_obs=lambda: {"image": "test image"},
        close_env=lambda **kwargs: None,
    )
    namespace = {
        "copy": copy,
        "entry": {"episode_index": 0, "raw_seed": 4300000, "instruction": "test"},
        "captured": {},
    }
    exec(compile(ast.Module([capture], type_ignores=[]), "capture", "exec"), namespace)
    original = {"eval_video_log": True, "eval_video_save_dir": "videos"}
    namespace["capture_eval"]("click_bell", environment, original, None, 4300000)
    assert observed["eval_mode"] is True
    assert observed["eval_video_log"] is False
    assert "eval_video_save_dir" not in observed
    assert original == {"eval_video_log": True, "eval_video_save_dir": "videos"}


@pytest.mark.parametrize("failure_stage", ["expert", "rollout"])
def test_seed_scan_continues_after_init_and_cleanup_errors(tmp_path, failure_stage):
    import time

    import numpy as np

    source = load_file("examples/robotwin/freeze_seeds.py")

    class Environment:
        plan_success = True
        calls = 0

        def setup_demo(self, seed, **kwargs):
            self.calls += 1
            assert kwargs["eval_mode"] is True
            if seed == 4300000 and (failure_stage == "expert" or self.calls == 2):
                raise RuntimeError("initialization failed")

        def play_once(self):
            return {"info": {}}

        def check_success(self):
            return True

        def close_env(self, **kwargs):
            raise RuntimeError("cleanup failed")

    path = tmp_path / "seeds.jsonl"
    # Resume a journal interrupted before its first complete seed was written.
    path.write_text('{"episode_index":')
    with pytest.warns(RuntimeWarning, match="unfinished"):
        accepted = episode_records.read_records(path, repair=True)
    tree = ast.parse((ROOT / "examples/robotwin/freeze_seeds.py").read_text())
    function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "freeze_eval")
    stats = {"expert_check_errors": 0, "expert_check_failures": 0, "rollout_init_failures": 0}
    ns = {
        "args": types.SimpleNamespace(target_count=1),
        "accepted": accepted,
        "scan_stats": stats,
        "np": np,
        "time": time,
        "started_at": time.time(),
        "jsonl_path": path,
        "episode_records": episode_records,
        "UnStableError": type("UnStableError", (Exception,), {}),
        "traceback": types.SimpleNamespace(print_exc=lambda: None),
        "_close_env_safely": source._close_env_safely,
        "generate_episode_descriptions": lambda *args: [{"unseen": ["frozen instruction"]}],
    }
    exec(compile(ast.Module([function], type_ignores=[]), "seed_scan", "exec"), ns)
    ns["freeze_eval"](
        "click_bell", Environment(), {"render_freq": 0}, None, 4300000, test_num=1, instruction_type="unseen"
    )
    records = episode_records.read_records(path)
    assert records == [{"episode_index": 0, "raw_seed": 4300001, "instruction": "frozen instruction"}]
    assert stats["expert_check_errors" if failure_stage == "expert" else "rollout_init_failures"] == 1


@pytest.mark.parametrize(
    ("states", "expected_rate", "ratio"),
    [
        (["evaluated", "evaluated", "env_failed", "timeout_failed"], 50.0, "1/2"),
        (["env_failed", "timeout_failed"], None, "0/0"),
    ],
)
def test_robotwin_partial_metrics(tmp_path, states, expected_rate, ratio):
    summary = load_file("scripts/summarize_robotwin_eval.py")
    (tmp_path / "tasks.txt").write_text(f"adjust_bottle_clean,0,{len(states)}\n")
    write_records(
        tmp_path / "conditions/adjust_bottle_clean/episodes.jsonl",
        [{"episode_index": i, "state": state, "success": i == 0} for i, state in enumerate(states)],
    )
    summary.main(tmp_path)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["success_rate"] == expected_rate
    with (tmp_path / "summary.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert row["successes_valid"] == ratio


def test_robotwin_reports_mean_of_task_means(tmp_path, capsys):
    summary = load_file("scripts/summarize_robotwin_eval.py")
    for name, count, wins in [("a_clean", 2, 2), ("b_clean", 1, 0), ("a_randomized", 3, 0)]:
        write_records(
            tmp_path / f"conditions/{name}/episodes.jsonl",
            [{"episode_index": i, "state": "evaluated", "success": i < wins} for i in range(count)],
        )
    summary.main(tmp_path)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["clean"]["task_average_success_rate"] == 50
    assert report["mean_clean_randomized_success_rate"] == 25
    assert report["success_rate"] == report["overall"]["success_rate"] == 25
    assert report["clean"]["success_rate"] == 50
    assert report["clean"]["pooled_success_rate"] == 66.67
    assert report["pooled_success_rate"] == report["overall"]["pooled_success_rate"] == 33.33
    assert report["successes_valid"] == "2/6"
    assert "overall: mean of setting task averages = 25.0%" in capsys.readouterr().out


@pytest.mark.parametrize(("randomized_count", "expected"), [(3, 50.0), (0, None)])
def test_robotwin_partial_setting_means_are_not_pooled(tmp_path, randomized_count, expected):
    summary = load_file("scripts/summarize_robotwin_eval.py")
    (tmp_path / "tasks.txt").write_text("a_clean,0,3\na_randomized,0,3\n")
    write_records(
        tmp_path / "conditions/a_clean/episodes.jsonl", [{"episode_index": 0, "state": "evaluated", "success": True}]
    )
    write_records(
        tmp_path / "conditions/a_randomized/episodes.jsonl",
        [{"episode_index": i, "state": "evaluated", "success": False} for i in range(randomized_count)],
    )
    summary.main(tmp_path)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["success_rate"] == report["mean_clean_randomized_success_rate"] == expected
    assert report["pooled_success_rate"] == (25.0 if randomized_count else 100.0)
    assert not report["complete"]


@pytest.mark.parametrize("benchmark", ["libero", "robotwin"])
def test_local_policy_forwards_all_sampling_overrides(benchmark):
    local = load_file("src/openpi/serving/local_eval_policy.py")
    server = types.ModuleType("scripts.serve_policy")
    server.Args = lambda **kw: types.SimpleNamespace(**kw)
    server.Checkpoint = lambda **kw: types.SimpleNamespace(**kw)
    server.create_policy = mock.Mock(return_value="policy")
    sampling = {
        "sag_residual_window_size": 2,
        "sag_residual_threshold": 0.25,
        "sag_coupling_window_size": 6,
        "sag_coupling_lambda": 0.2,
        "sag_coupling_lambda_last_step": None,
    }
    with mock.patch.dict(sys.modules, {"scripts.serve_policy": server}):
        assert (
            local.create_local_eval_policy(
                benchmark=benchmark, checkpoint_dir="weights", num_inference_steps=20, sample_options=sampling
            )
            == "policy"
        )
    args = server.create_policy.call_args.args[0]
    assert args.num_inference_steps == 20
    assert args.disable_pytorch_compile
    assert all(getattr(args, key) == value for key, value in sampling.items())


@pytest.mark.parametrize("benchmark", ["libero", "libero-plus", "robotwin"])
def test_latency_capture_and_run_share_input_path(tmp_path, benchmark):
    entry = load_file("scripts/run_latency_evaluation.py")
    args = types.SimpleNamespace(
        command="capture",
        benchmark=benchmark,
        input_dir=tmp_path / "inputs",
        output_dir=tmp_path / "results",
        seed_list_dir=tmp_path / "seeds",
        robotwin_root=tmp_path / "robotwin",
    )
    capture, _ = entry.build_command(args, [])
    args.command = "run"
    run, cwd = entry.build_command(args, ["--num-inference-steps", "20"])
    assert capture[capture.index("--output-dir") + 1] == run[run.index("--input-dir") + 1]
    assert run[-2:] == ["--num-inference-steps", "20"]
    assert cwd == ROOT


def test_latency_summary_base_only_contains_mean_and_std(tmp_path):
    helper = load_file("src/openpi/shared/latency_summary.py")
    timing = {"mean_ms": 12.5, "std_ms": 1.25, "count": 10, "samples_ms": [11.25, 13.75]}
    helper.write_summary(
        tmp_path, {"base": {stage: {"cuda_event_ms": timing} for stage in ("visual", "action", "overall")}}
    )
    with (tmp_path / "summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["method"] == "base"
    assert float(rows[0]["action_std_ms"]) == 1.25
    assert not any("speedup" in key for key in rows[0])


@pytest.mark.parametrize(
    ("script", "window", "streams", "last"),
    [
        ("benchmark_pi05_latency.py", 4, tuple(range(8)), None),
        ("benchmark_pi05_robotwin_latency.py", 8, (0,), 0.01),
    ],
)
def test_latency_defaults_match_pi05_paper(script, window, streams, last):
    definitions = load_definitions(
        "scripts/" + script,
        ["Args"],
        DEFAULT_SAG_COUPLING_STREAM_INDICES=tuple(range(8)),
        DEFAULT_SAG_COUPLING_TOTAL_SEED=42,
    )
    args = definitions.Args()
    assert (args.num_inference_steps, args.warmup, args.iterations) == (10, 5, 10)
    assert args.sag_residual_threshold == 0.4
    assert args.sag_residual_window_size == window
    assert args.sag_coupling_stream_indices == streams
    assert args.sag_coupling_lambda_last_step == last


def test_conversion_copies_assets_from_checkpoint_root(tmp_path):
    source = tmp_path / "checkpoint"
    output = tmp_path / "converted"
    (source / "assets/libero").mkdir(parents=True)
    (source / "assets/libero/norm_stats.json").write_text('{"norm_stats": {}}')
    tree = ast.parse((ROOT / "examples/convert_jax_model_to_pytorch.py").read_text())
    func = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "convert_pi0_checkpoint"
    )
    start = next(
        i
        for i, node in enumerate(func.body)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "assets_source"
    )
    exec(
        compile(ast.Module(body=func.body[start : start + 3], type_ignores=[]), "assets_copy", "exec"),
        {
            "pathlib": __import__("pathlib"),
            "shutil": __import__("shutil"),
            "checkpoint_dir": str(source),
            "output_path": str(output),
        },
    )
    assert (output / "assets/libero/norm_stats.json").is_file()


def test_seed_preparation_rejects_changed_seed(tmp_path, monkeypatch):
    prep = load_file("scripts/prepare_robotwin_seeds.py")
    robotwin = tmp_path / "robotwin"
    (robotwin / "task_config").mkdir(parents=True)
    (robotwin / "task_config/_eval_step_limit.yml").write_text("adjust_bottle: 100\n")
    output = tmp_path / "seeds"
    output.mkdir()
    (output / "adjust_bottle_clean.json").write_text(json.dumps({"seed_arg": 43}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--robotwin-root",
            str(robotwin),
            "--output-dir",
            str(output),
            "--tasks",
            "adjust_bottle",
            "--settings",
            "clean",
        ],
    )
    with pytest.raises(ValueError, match="Settings differ"):
        prep.main()


def test_timeout_does_not_replace_finished_rollout(tmp_path):
    helper = load_file("scripts/robotwin_mark_timeout.py")
    path = tmp_path / "episodes.jsonl"
    write_records(path, [{"episode_index": 0, "state": "evaluated", "success": True}])
    helper.mark_timeout(path, 0, 4300000)
    helper.mark_timeout(path, 1, 4300001)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 2
    assert records[0]["state"] == "evaluated"
    assert records[1]["state"] == "timeout_failed"


@pytest.mark.parametrize("completed", [False, True])
def test_watchdog_only_identifies_the_inflight_episode(tmp_path, monkeypatch, capsys, completed):
    helper = load_file("scripts/robotwin_first_missing.py")
    path = tmp_path / "episodes.jsonl"
    write_records(path, [{"episode_index": 0, "state": "evaluated"}] if completed else [])
    (tmp_path / "episodes.0.progress.json").write_text(json.dumps({"episode_index": 0, "raw_seed": 4300000}))
    monkeypatch.setattr(sys, "argv", ["helper", "--inflight", str(path), "0"])
    helper.main()
    assert capsys.readouterr().out.strip() == ("" if completed else "0 4300000")


def _mock_official_main(config):
    test_num = 100
    return config["eval_num_episodes"], test_num


def test_official_episode_count_adapter_keeps_requested_count():
    helper = load_file("examples/robotwin/official_evaluator.py")
    official = types.SimpleNamespace(main=_mock_official_main)
    assert helper.run_official_main(official, {}, 3) == (3, 3)
    assert _mock_official_main({"eval_num_episodes": 100}) == (100, 100)


def _fake_robotwin_main(config):
    test_num = 100
    import eval_policy

    runtime_config = {"eval_video_log": True, "eval_video_save_dir": "eval_result/videos"}
    return eval_policy.eval_policy(
        config["task_name"], eval_policy.environment, runtime_config, None, 4300000, test_num=test_num
    )


def test_robotwin_worker_keeps_init_failure_and_success_despite_cleanup_error(tmp_path, monkeypatch):
    import numpy as np

    class Environment:
        render_freq = 0

        def setup_demo(self, now_ep_num, **kwargs):
            assert kwargs["eval_mode"] is True
            assert kwargs["eval_video_log"] is False
            assert "eval_video_save_dir" not in kwargs
            if now_ep_num == 0:
                raise RuntimeError("synthetic initialization error")
            self.take_action_cnt = 0
            self.step_lim = 2
            self.eval_success = False

        def close_env(self, **kwargs):
            raise RuntimeError("synthetic cleanup error")

        def set_instruction(self, instruction):
            self.instruction = instruction

        def get_obs(self):
            return {
                "joint_action": {"vector": np.zeros(14)},
                "observation": {
                    name: {"rgb": np.zeros((2, 2, 3), dtype=np.uint8)}
                    for name in ("head_camera", "left_camera", "right_camera")
                },
            }

        def take_action(self, action, action_type):
            self.take_action_cnt += 1
            self.eval_success = True

    worker = load_file("examples/robotwin/eval_worker.py")
    adapter = load_file("examples/robotwin/official_evaluator.py")
    official = types.ModuleType("eval_policy")
    official.environment = Environment()
    official.main = _fake_robotwin_main
    official.eval_policy = lambda *args, **kwargs: None
    official.eval_function_decorator = lambda *args: None
    official.parse_args_and_config = lambda: {
        "task_name": "adjust_bottle",
        "task_config": "demo_clean",
        "seed": 42,
        "instruction_type": "unseen",
    }
    renderer = types.ModuleType("test_render")
    renderer.Sapien_TEST = lambda: None
    client = types.ModuleType("openpi_client")
    client.websocket_client_policy = types.SimpleNamespace(
        WebsocketClientPolicy=lambda *args: types.SimpleNamespace(infer=lambda obs: {"actions": np.zeros((32, 14))})
    )
    monkeypatch.setitem(sys.modules, "eval_policy", official)
    monkeypatch.setitem(sys.modules, "official_evaluator", adapter)
    monkeypatch.setitem(sys.modules, "test_render", renderer)
    monkeypatch.setitem(sys.modules, "openpi_client", client)
    (tmp_path / "script").mkdir()
    seeds = tmp_path / "seeds.json"
    seeds.write_text(
        json.dumps(
            {
                "episodes": [
                    {"episode_index": i, "raw_seed": 4300000 + i, "instruction": "adjust bottle"} for i in range(2)
                ]
            }
        )
    )
    output = tmp_path / "episodes.jsonl"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "worker",
            "--seed-list",
            str(seeds),
            "--episode-count",
            "2",
            "--episodes-output",
            str(output),
            "--",
            "--config",
            "unused",
        ],
    )
    worker.main()
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [entry["state"] for entry in records] == ["env_failed", "evaluated"]
    assert records[0]["env_retries"] == 4
    assert records[1]["success"] is True
    assert records[1]["instruction"] == "adjust bottle"
    assert not (tmp_path / "episodes.0.progress.json").exists()


@pytest.mark.parametrize("task", ["place_object_scale", "put_object_cabinet", "open_laptop"])
def test_robotwin_success_state_is_refreshed_on_scene_change(task, monkeypatch):
    worker = load_definitions("examples/robotwin/eval_worker.py", ["_prime_rollout_state"])
    action = types.ModuleType("envs.utils.action")
    action.ArmTag = str
    transforms = types.ModuleType("envs.utils.transforms")
    transforms.get_face_prod = lambda rotation, *args: rotation[0]
    monkeypatch.setitem(sys.modules, "envs.utils.action", action)
    monkeypatch.setitem(sys.modules, "envs.utils.transforms", transforms)
    pose = types.SimpleNamespace(p=[0.1, 0, 0.7], q=[1, 0, 0, 0])
    actor = types.SimpleNamespace(get_pose=lambda: pose)
    environment = types.SimpleNamespace(object=actor, laptop=actor)
    worker._prime_rollout_state(environment, task)
    assert environment.arm_tag == ("left" if task == "open_laptop" else "right")
    pose.p = [-0.1, 0, 0.9]
    pose.q = [-1, 0, 0, 0]
    worker._prime_rollout_state(environment, task)
    assert environment.arm_tag == ("right" if task == "open_laptop" else "left")
    if task == "put_object_cabinet":
        assert environment.origin_z == 0.9


@pytest.mark.parametrize("script", ["run_libero_eval.sh", "run_libero_plus_eval.sh"])
@pytest.mark.parametrize("modern_client", [False, True])
def test_launcher_websocket_patch_supports_old_and_new_clients(script, modern_client, monkeypatch):
    modules = {
        name: types.ModuleType(name)
        for name in (
            "websockets",
            "websockets.asyncio",
            "websockets.asyncio.server",
            "websockets.sync",
            "websockets.sync.client",
        )
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, attr = name.rsplit(".", 1)
            setattr(modules[parent], attr, module)
    calls = []

    def old_connect(uri, **kwargs):
        # Like 13.1, unknown keywords would be forwarded to socket.create_connection.
        assert "ping_interval" not in kwargs
        assert "ping_timeout" not in kwargs
        calls.append(uri)

    def new_connect(uri, *, ping_interval=20, ping_timeout=20, **kwargs):
        assert ping_interval is None
        assert ping_timeout is None
        calls.append(uri)

    client = modules["websockets.sync.client"]
    client.connect = new_connect if modern_client else old_connect
    server = modules["websockets.asyncio.server"]
    server.serve = lambda *args, **kwargs: kwargs
    source = (ROOT / "scripts" / script).read_text().split("<<'PY'", 1)[1].split("\nPY", 1)[0]
    exec(compile(source, "launcher_sitecustomize", "exec"), {})
    client.connect("ws://localhost:8000", open_timeout=1)
    assert calls == ["ws://localhost:8000"]
    assert server.serve()["ping_interval"] is None


@pytest.mark.parametrize(
    ("script", "suite", "horizon"),
    [
        ("benchmark_pi05_latency.py", "libero_spatial", 10),
        ("benchmark_pi05_robotwin_latency.py", "click_bell_clean", 32),
    ],
)
def test_latency_methods_share_one_loaded_model(tmp_path, script, suite, horizon):
    import numpy as np
    import torch

    instances = []
    calls = []

    class Model:
        def __init__(self):
            self.last_sampling_stats = {}
            instances.append(self)
            self.paligemma_with_expert = types.SimpleNamespace(to_bfloat16_for_selected_params=lambda _: None)

        def to(self, device):
            return self

        def eval(self):
            return self

        def prepare_inference_inputs(self, observation):
            return None

        def sample_actions(self, *args, **kwargs):
            calls.append((self, kwargs["action_infer_mode"]))
            return torch.zeros((1, horizon, 32))

    @dataclasses.dataclass
    class ModelConfig:
        pytorch_compile_mode: str | None = "default"
        action_horizon: int = horizon
        action_dim: int = 32

        def load_pytorch(self, *args):
            assert self.pytorch_compile_mode is None
            return Model()

    data_config = types.SimpleNamespace(
        asset_id="test",
        use_quantile_norm=True,
        data_transforms=types.SimpleNamespace(inputs=[]),
        model_transforms=types.SimpleNamespace(inputs=[]),
    )

    @dataclasses.dataclass
    class Config:
        model: ModelConfig = dataclasses.field(default_factory=ModelConfig)
        assets_dirs: object = None
        data: object = dataclasses.field(
            default_factory=lambda: types.SimpleNamespace(create=lambda *args: data_config)
        )

    def paired_benchmark(callback, **kwargs):
        callback(lambda _: contextlib.nullcontext())
        return types.SimpleNamespace(
            overall=types.SimpleNamespace(cuda_event_samples_ms=[1.0], host_synchronized_samples_ms=[1.0]),
            stage_samples_ms={"visual": [0.5], "action": [0.5]},
        )

    filename = f"pi05_{suite}_task0_seed0.pt" if horizon == 10 else f"pi05_robotwin_{suite}.pt"
    (tmp_path / filename).touch()
    names = [
        node.name
        for node in ast.parse((ROOT / "scripts" / script).read_text()).body
        if isinstance(node, ast.FunctionDef | ast.ClassDef)
    ]
    entry = load_definitions(
        "scripts/" + script,
        names,
        statistics=statistics,
        np=np,
        torch=types.SimpleNamespace(
            Tensor=torch.Tensor,
            device=torch.device,
            as_tensor=torch.as_tensor,
            float32=torch.float32,
            isfinite=torch.isfinite,
            cuda=types.SimpleNamespace(set_device=lambda _: None, empty_cache=lambda: None),
            load=lambda *args, **kwargs: {"raw_observation": torch.zeros(1), "metadata": {}},
        ),
        jax=types.SimpleNamespace(tree=types.SimpleNamespace(map=lambda fn, value: fn(value))),
        _transforms=types.SimpleNamespace(
            compose=lambda _: lambda value: value, Normalize=lambda *args, **kwargs: None
        ),
        _checkpoints=types.SimpleNamespace(load_norm_stats=lambda *args: None),
        _config=types.SimpleNamespace(get_config=lambda _: Config()),
        _model=types.SimpleNamespace(Observation=types.SimpleNamespace(from_dict=lambda value: value)),
        DEFAULT_SAG_COUPLING_STREAM_INDICES=(0, 1),
        DEFAULT_SAG_COUPLING_TOTAL_SEED=42,
        derive_sag_coupling_streams=lambda **kwargs: [
            types.SimpleNamespace(stream_index=i, process_noise_seed=i, acceptance_seed=i + 10)
            for i in kwargs["stream_indices"]
        ],
        run_cuda_paired_benchmark=paired_benchmark,
        write_summary=load_file("src/openpi/shared/latency_summary.py").write_summary,
    )
    entry.main(entry.Args(input_dir=tmp_path, output_dir=tmp_path / "results", suites=suite, device="cpu"))
    assert len(instances) == 1
    assert {mode for _, mode in calls} == {"base", "sag_residual", "sag_coupling"}
    assert all(model is instances[0] for model, _ in calls)
    summary = json.loads((tmp_path / "results/summary.json").read_text())
    assert set(summary) == {"base", "sag_residual", "sag_coupling"}
