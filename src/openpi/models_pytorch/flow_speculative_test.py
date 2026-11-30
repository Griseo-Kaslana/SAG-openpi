import math

import pytest
import torch

from openpi.models_pytorch import flow_speculative as flow


def _serial_reference(
    *,
    initial_state: torch.Tensor,
    timesteps: torch.Tensor,
    deltas: torch.Tensor,
    target_predictor: flow.TargetVelocityFn,
    noise_strength: float,
    noise_generator: torch.Generator | None = None,
    noise_strength_schedule: list[float] | None = None,
) -> tuple[torch.Tensor, dict]:
    """Sample the stochastic SAG-Coupling reference chain without speculation."""
    flow._validate_inputs(initial_state, timesteps, deltas)
    noise_strength = float(noise_strength)
    if not math.isfinite(noise_strength) or noise_strength < 0:
        raise ValueError(f"`noise_strength` must be finite and non-negative, got {noise_strength}")

    state = initial_state.to(dtype=torch.float32)
    lambda_schedule = flow._resolve_lambda_schedule(noise_strength, noise_strength_schedule, timesteps.numel())
    stats = {
        "target_calls": 0,
        "target_steps": 0,
        "target_batch_sizes": [],
        "noise_scales": [],
        "state_dtype": str(state.dtype),
    }

    for step_index, (timestep, delta) in enumerate(zip(timesteps, deltas, strict=True)):
        lambda_squared = lambda_schedule[step_index]
        step_timestep = timestep.reshape(1).to(device=state.device, dtype=state.dtype)
        step_delta = delta.to(device=state.device, dtype=state.dtype)
        velocity = flow._target_velocity(target_predictor, state, step_timestep, stats)
        if lambda_squared == 0.0:
            state = state + velocity.to(dtype=state.dtype) * step_delta
            stats["noise_scales"].append(0.0)
            continue

        mean, sigma = flow._sag_coupling_transition_mean(
            state,
            velocity,
            step_timestep,
            step_delta,
            lambda_squared,
        )
        noise = flow._draw_noise(state, noise_generator)
        state = mean + sigma * noise
        stats["noise_scales"].append(float(sigma.detach().item()))

    return state, stats


def _four_step_grid():
    return torch.tensor([1.0, 0.75, 0.5, 0.25]), torch.full((4,), -0.25)


def test_sag_coupling_exact_clean_action_field_matches_serial_chain():
    initial = torch.zeros((1, 2, 1))
    clean_action = torch.tensor([[[1.0], [-1.0]]])
    timesteps, deltas = _four_step_grid()

    def predictor(states, times):
        return (states - clean_action) / times.view(-1, 1, 1)

    serial, _ = _serial_reference(
        initial_state=initial,
        timesteps=timesteps,
        deltas=deltas,
        target_predictor=predictor,
        noise_strength=0.2,
        noise_generator=torch.Generator().manual_seed(29),
    )
    speculative, stats = flow.sag_coupling_speculative_sample(
        initial_state=initial,
        timesteps=timesteps,
        deltas=deltas,
        target_predictor=predictor,
        noise_strength=0.2,
        proposal_noise_generator=torch.Generator().manual_seed(29),
        acceptance_generator=torch.Generator().manual_seed(30),
        window_size=4,
    )

    assert torch.equal(speculative, serial)
    assert stats["actual_acceptances"] == [[True, True, True, True]]
    assert stats["delta_norms"] == [[0.0, 0.0, 0.0, 0.0]]


def test_sag_coupling_rejection_reflection_and_clean_action_reuse():
    initial = torch.zeros((1, 1, 1))
    timesteps, deltas = _four_step_grid()
    batches = []

    def predictor(states, times):
        batches.append(int(states.shape[0]))
        return torch.where(
            times.view(-1, 1, 1) == 0.75,
            torch.full_like(states, 50.0),
            torch.zeros_like(states),
        )

    _output, stats = flow.sag_coupling_speculative_sample(
        initial_state=initial,
        timesteps=timesteps,
        deltas=deltas,
        target_predictor=predictor,
        noise_strength=0.2,
        proposal_noise_generator=torch.Generator().manual_seed(51),
        acceptance_generator=torch.Generator().manual_seed(52),
        window_size=2,
        reuse_rejected_clean_action=True,
    )

    assert batches == [1, 2, 2, 1]
    assert stats["window_advancements"] == [2, 1, 1]
    assert stats["rejection_offsets"] == [1, 0, 0]
    assert stats["reused_clean_action_starts"] == 2
    assert stats["reflection_count"] == 3


def test_sag_coupling_zero_noise_serial_matches_base_euler():
    initial = torch.ones((1, 1, 1))
    timesteps, deltas = _four_step_grid()

    def predictor(states, times):
        del times
        return torch.full_like(states, 2.0)

    output, _ = _serial_reference(
        initial_state=initial,
        timesteps=timesteps,
        deltas=deltas,
        target_predictor=predictor,
        noise_strength=0.0,
    )

    assert torch.equal(output, torch.full_like(initial, -1.0))


@pytest.mark.parametrize("zero_step", [0, 1, 3])
def test_speculative_coupling_rejects_degenerate_gaussian_before_prediction(zero_step):
    timesteps, deltas = _four_step_grid()
    schedule = [0.1] * 4
    schedule[zero_step] = 0.0

    def predictor(states, times):
        pytest.fail("Invalid noise schedule must be rejected before model evaluation")

    with pytest.raises(ValueError, match="positive noise strength at every step"):
        flow.sag_coupling_speculative_sample(
            initial_state=torch.ones((1, 2, 2)),
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.1,
            noise_strength_schedule=schedule,
        )


def test_positive_final_lambda_still_matches_serial_for_exact_drafts():
    initial = torch.zeros((1, 2, 1))
    clean_action = torch.tensor([[[1.0], [-1.0]]])
    timesteps, deltas = _four_step_grid()

    def predictor(states, times):
        return (states - clean_action) / times.view(-1, 1, 1)

    common = {
        "initial_state": initial,
        "timesteps": timesteps,
        "deltas": deltas,
        "target_predictor": predictor,
        "noise_strength": 0.1,
        "noise_strength_schedule": [0.1, 0.1, 0.1, 0.01],
    }
    serial, _ = _serial_reference(
        **common,
        noise_generator=torch.Generator().manual_seed(29),
    )
    speculative, _ = flow.sag_coupling_speculative_sample(
        **common,
        proposal_noise_generator=torch.Generator().manual_seed(29),
    )
    assert torch.isfinite(speculative).all()
    assert torch.equal(speculative, serial)


def test_sag_residual_recovers_at_first_residual_failure():
    initial = torch.zeros((1, 1, 1))
    timesteps, deltas = _four_step_grid()
    batches = []

    def predictor(states, times):
        del times
        batches.append(int(states.shape[0]))
        output = torch.ones_like(states)
        output[2:] = 3.0
        return output

    output, stats = flow.sag_residual_sample(
        initial_state=initial,
        timesteps=timesteps,
        deltas=deltas,
        target_predictor=predictor,
        residual_threshold=0.1,
        initial_velocity=torch.ones_like(initial),
        window_size=4,
    )

    assert torch.equal(output, torch.tensor([[[-1.5]]]))
    assert batches == [4, 1]
    assert stats["accepted_steps"] == 2
    assert stats["rejected_steps"] == 2
    assert stats["window_advancements"] == [3, 1]
    assert stats["accepted_prefix_lengths"] == [2, 0]


def test_sag_residual_full_window_acceptance():
    initial = torch.zeros((1, 1, 1))
    timesteps, deltas = _four_step_grid()
    batches = []

    def predictor(states, times):
        del times
        batches.append(int(states.shape[0]))
        return torch.ones_like(states)

    output, stats = flow.sag_residual_sample(
        initial_state=initial,
        timesteps=timesteps,
        deltas=deltas,
        target_predictor=predictor,
        residual_threshold=0.0,
        initial_velocity=torch.ones_like(initial),
        window_size=4,
    )

    assert torch.equal(output, torch.tensor([[[-1.0]]]))
    assert batches == [4]
    assert stats["accepted_steps"] == 4
    assert stats["rejected_steps"] == 0
