"""Prepare LIBERO paths before its import can request interactive input."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import tempfile


def ensure_libero_config(default_dir: Path) -> Path:
    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", default_dir)).expanduser().resolve()
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    config_file = config_dir / "config.yaml"
    if config_file.exists():
        return config_file

    # Find the installed package without importing its interactive initializer.
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("Install LIBERO or LIBERO-Plus in this simulator environment first")
    roots = [Path(location) / "libero" for location in spec.submodule_search_locations]
    benchmark_root = next((root for root in roots if (root / "__init__.py").is_file()), None)
    if benchmark_root is None:
        raise ImportError("Cannot locate the installed libero.libero package")
    paths = {
        "benchmark_root": str(benchmark_root),
        "bddl_files": str(benchmark_root / "bddl_files"),
        "init_states": str(benchmark_root / "init_files"),
        "datasets": str(benchmark_root.parent / "datasets"),
        "assets": str(benchmark_root / "assets"),
    }
    config_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=config_dir, delete=False) as stream:
        temporary = Path(stream.name)
        # JSON is valid YAML and avoids importing the simulator to obtain its defaults.
        json.dump(paths, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        try:
            # Publish a complete file once, even when multiple clients start together.
            os.link(temporary, config_file)
        except FileExistsError:
            pass
    finally:
        temporary.unlink()
    return config_file
