"""Deterministic independent random streams for SAG-Coupling benchmarks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import blake2b

DEFAULT_SAG_COUPLING_STREAM_INDICES = tuple(range(8))
DEFAULT_SAG_COUPLING_TOTAL_SEED = 42
_MAX_TORCH_SEED = (1 << 63) - 1
_DOMAIN = b"openpi-sag-v1"


@dataclass(frozen=True)
class SAGCouplingRandomStream:
    """Independent process-noise and acceptance seeds for one timing stream."""

    stream_index: int
    process_noise_seed: int
    acceptance_seed: int


def _derive_seed(
    *,
    total_seed: int,
    input_name: str,
    input_id: int,
    stream_index: int,
    stream_name: str,
) -> int:
    payload = "\x00".join(
        (
            str(int(total_seed)),
            str(input_name),
            str(int(input_id)),
            str(int(stream_index)),
            stream_name,
        )
    ).encode("utf-8")
    digest = blake2b(payload, digest_size=8, person=_DOMAIN).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % _MAX_TORCH_SEED


def _input_identity(metadata: Mapping[str, object]) -> tuple[str, int]:
    """Resolve the stable identity fields used by LIBERO and RoboTwin inputs."""
    input_name = metadata.get("task_suite", metadata.get("condition", "unknown"))
    input_id = metadata.get("task_id", metadata.get("episode_index", 0))
    if not isinstance(input_name, str) or not input_name:
        raise ValueError("latency input metadata must contain a non-empty task_suite or condition")
    if isinstance(input_id, bool) or not isinstance(input_id, int):
        raise ValueError("latency input metadata must contain an integer task_id or episode_index")
    return input_name, input_id


def derive_sag_coupling_streams(
    *,
    metadata: Mapping[str, object],
    total_seed: int = DEFAULT_SAG_COUPLING_TOTAL_SEED,
    stream_indices: Sequence[int] = DEFAULT_SAG_COUPLING_STREAM_INDICES,
) -> tuple[SAGCouplingRandomStream, ...]:
    """Derive reproducible independent streams for one captured observation."""
    input_name, input_id = _input_identity(metadata)
    indices = tuple(int(index) for index in stream_indices)
    if not indices:
        raise ValueError("SAG-Coupling requires at least one random stream")
    if any(index < 0 for index in indices):
        raise ValueError("SAG-Coupling stream indices must be non-negative")
    if len(set(indices)) != len(indices):
        raise ValueError("SAG-Coupling stream indices must be unique")

    streams = []
    for stream_index in indices:
        process_noise_seed = _derive_seed(
            total_seed=total_seed,
            input_name=input_name,
            input_id=input_id,
            stream_index=stream_index,
            stream_name="process_noise",
        )
        acceptance_seed = _derive_seed(
            total_seed=total_seed,
            input_name=input_name,
            input_id=input_id,
            stream_index=stream_index,
            stream_name="acceptance",
        )
        if acceptance_seed == process_noise_seed:
            acceptance_seed = (acceptance_seed + 1) % _MAX_TORCH_SEED
        streams.append(
            SAGCouplingRandomStream(
                stream_index=stream_index,
                process_noise_seed=process_noise_seed,
                acceptance_seed=acceptance_seed,
            )
        )
    return tuple(streams)
