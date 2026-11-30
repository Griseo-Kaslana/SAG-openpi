from types import SimpleNamespace

import torch
from transformers.cache_utils import DynamicCache

from openpi.models_pytorch.pi0_pytorch import PI0Pytorch


class _FakePaliGemmaWithExpert:
    def __init__(self, cache):
        self.paligemma = SimpleNamespace(
            language_model=SimpleNamespace(config=SimpleNamespace(_attn_implementation=None))
        )
        self._cache = cache

    def forward(self, **kwargs):
        del kwargs
        return None, self._cache


def test_pi05_speculative_bridge_expands_prefix_cache_for_candidate_batch():
    model = PI0Pytorch.__new__(PI0Pytorch)
    torch.nn.Module.__init__(model)
    model.pi05 = True
    model.config = SimpleNamespace(action_horizon=2, action_dim=1)
    model._last_sampling_stats = None

    cache = DynamicCache()
    cache.update(torch.zeros((1, 1, 2, 1)), torch.zeros((1, 1, 2, 1)), 0)
    model.paligemma_with_expert = _FakePaliGemmaWithExpert(cache)

    state = torch.zeros((1, 1))
    model._preprocess_observation = lambda observation, train: ([], [], None, None, state)
    model.embed_prefix = lambda images, img_masks, lang_tokens, lang_masks: (
        torch.zeros((1, 2, 1)),
        torch.ones((1, 2), dtype=torch.bool),
        torch.zeros((1, 2), dtype=torch.bool),
    )

    clean_action = torch.tensor([[[1.0], [-1.0]]])
    target_batches = []

    def fake_denoise_step(expanded_state, expanded_prefix_masks, expanded_cache, states, times):
        target_batches.append(
            {
                "state": int(expanded_state.shape[0]),
                "prefix": int(expanded_prefix_masks.shape[0]),
                "cache": int(expanded_cache.key_cache[0].shape[0]),
                "cache_shape": tuple(expanded_cache.key_cache[0].shape),
                "states": int(states.shape[0]),
                "times": times.detach().cpu().tolist(),
            }
        )
        return (states - clean_action) / times.view(-1, 1, 1)

    model.denoise_step = fake_denoise_step
    observation = SimpleNamespace(state=state)
    output = model.sample_actions(
        "cpu",
        observation,
        noise=torch.zeros((1, 2, 1)),
        num_steps=4,
        action_infer_mode="sag_coupling",
        sag_coupling_lambda=0.2,
        sag_coupling_window_size=4,
        sag_coupling_process_noise_seed=29,
        sag_coupling_acceptance_seed=30,
    )

    assert output.shape == (1, 2, 1)
    assert target_batches[0]["states"] == 1
    assert target_batches[1]["states"] == 3
    assert target_batches[1]["state"] == 3
    assert target_batches[1]["prefix"] == 3
    assert target_batches[1]["cache"] == 3
    assert target_batches[1]["cache_shape"] == (3, 1, 2, 1)
    assert target_batches[1]["times"] == [0.75, 0.5, 0.25]
    assert cache.key_cache[0].shape[0] == 1
    assert model.last_sampling_stats["actual_acceptances"] == [[True, True, True, True]]
