"""Read official LIBERO NumPy initial states with old and new PyTorch versions."""

import numpy as np


def get_task_init_states(task_suite, task_id):
    import torch

    safe_globals = getattr(torch.serialization, "safe_globals", None)
    if safe_globals is None:
        # The original Python 3.8 client uses PyTorch 1.11.
        return task_suite.get_task_init_states(task_id)

    # Keep the benchmark's path/reshape logic and PyTorch's restricted loader.
    # Official initial-state files contain NumPy float arrays, not only tensors.
    numpy_types = [
        np.core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype(np.float32)),
        type(np.dtype(np.float64)),
    ]
    with safe_globals(numpy_types):
        return task_suite.get_task_init_states(task_id)
