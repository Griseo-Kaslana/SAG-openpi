"""Deterministic task/trial seeds for restart-safe LIBERO-plus evaluation."""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import torch

SEED_PROTOCOL_NAME = "libero-plus-task-trial-v1"


def derive_episode_seed(
    base_seed: int,
    task_suite: str,
    task_id: int,
    trial_idx: int,
) -> int:
    """Derive a stable uint32 seed without depending on worker assignment."""
    payload = f"{SEED_PROTOCOL_NAME}:{int(base_seed)}:{task_suite}:{int(task_id)}:{int(trial_idx)}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return 1 + int.from_bytes(digest[:8], "big") % (2**32 - 2)


def apply_plus_seed(seed: int) -> None:
    """Seed one Plus task/trial without launcher-rank offsets."""
    seed = int(seed)
    if not 0 < seed < 2**32 - 1:
        raise ValueError("LIBERO-plus episode seed must be inside uint32 bounds.")
    os.environ["EXPERIMENT_GLOBAL_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
