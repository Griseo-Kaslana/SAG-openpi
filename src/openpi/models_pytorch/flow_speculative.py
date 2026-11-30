"""Speculative samplers for PI0.5 flow-matching inference.

This module deliberately contains no model or observation code. A caller provides
a target velocity function accepting a batch of normalized action states and
timesteps. Times are normalized to ``(0, 1]`` and deltas are negative Euler
increments, matching PI0.5's uniform inference schedule.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math

import torch

TargetVelocityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _validate_inputs(
    initial_state: torch.Tensor,
    timesteps: torch.Tensor,
    deltas: torch.Tensor,
) -> None:
    if initial_state.ndim < 1 or initial_state.shape[0] != 1:
        raise ValueError(
            "Speculative sampling currently requires a leading batch dimension of one, "
            f"got shape {tuple(initial_state.shape)}"
        )
    if timesteps.ndim != 1 or deltas.ndim != 1:
        raise ValueError(f"`timesteps` and `deltas` must be 1D, got {tuple(timesteps.shape)} and {tuple(deltas.shape)}")
    if timesteps.shape != deltas.shape:
        raise ValueError(
            f"`timesteps` and `deltas` must have the same length, got {timesteps.shape[0]} and {deltas.shape[0]}"
        )
    if timesteps.numel() == 0:
        raise ValueError("At least one inference step is required.")
    if not torch.isfinite(timesteps).all() or not torch.isfinite(deltas).all():
        raise ValueError("`timesteps` and `deltas` must contain only finite values.")
    if not bool(((timesteps > 0) & (timesteps <= 1)).all()):
        raise ValueError("PI0.5 flow timesteps must be in the normalized interval (0, 1].")
    if not bool((deltas < 0).all()):
        raise ValueError("PI0.5 flow deltas must be strictly negative.")


def _validate_window_size(window_size: int) -> int:
    window_size = int(window_size)
    if window_size < 2:
        raise ValueError(f"`window_size` must be at least 2, got {window_size}")
    return window_size


def _target_velocity(
    target_predictor: TargetVelocityFn,
    states: torch.Tensor,
    timesteps: torch.Tensor,
    stats: dict,
) -> torch.Tensor:
    velocity = target_predictor(states, timesteps)
    if not isinstance(velocity, torch.Tensor) or velocity.shape != states.shape:
        got_shape = None if not isinstance(velocity, torch.Tensor) else tuple(velocity.shape)
        raise ValueError(
            "`target_predictor` must return a tensor with the same shape as its state input, "
            f"got {got_shape} for input {tuple(states.shape)}"
        )
    if not torch.isfinite(velocity).all():
        raise ValueError("`target_predictor` returned non-finite velocities.")
    stats["target_calls"] += 1
    stats["target_steps"] += int(states.shape[0])
    stats["target_batch_sizes"].append(int(states.shape[0]))
    return velocity


def _draw_noise(reference: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    noise_device = reference.device if generator is None else torch.device(generator.device)
    noise = torch.randn(reference.shape, generator=generator, device=noise_device, dtype=torch.float32)
    return noise.to(device=reference.device, dtype=reference.dtype)


def _draw_uniform(reference: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    random_device = reference.device if generator is None else torch.device(generator.device)
    value = torch.rand((), generator=generator, device=random_device, dtype=torch.float32)
    return value.to(device=reference.device)


def _sag_coupling_transition_mean(
    state: torch.Tensor,
    velocity: torch.Tensor,
    timestep: torch.Tensor,
    delta: torch.Tensor,
    lambda_squared: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the Gaussian mean and noise scale for one SAG-Coupling transition."""
    tau = timestep.reshape(1).to(device=state.device, dtype=state.dtype)
    step_delta = delta.to(device=state.device, dtype=state.dtype)
    coefficient = 1.0 + 0.5 * lambda_squared * (1.0 - tau)
    drift = coefficient.view(-1, *([1] * (state.ndim - 1))) * velocity.to(dtype=state.dtype)
    drift = drift + 0.5 * lambda_squared * state
    mean = state + drift * step_delta
    variance = (-step_delta * tau) * lambda_squared
    sigma = torch.sqrt(variance).view(-1, *([1] * (state.ndim - 1)))
    return mean, sigma


def _clean_action_estimate(
    state: torch.Tensor,
    timestep: torch.Tensor,
    velocity: torch.Tensor,
) -> torch.Tensor:
    tau = timestep.reshape(1).to(device=state.device, dtype=state.dtype)
    return state - tau.view(-1, *([1] * (state.ndim - 1))) * velocity.to(dtype=state.dtype)


def _clean_action_draft_velocity(
    state: torch.Tensor,
    timestep: torch.Tensor,
    clean_action: torch.Tensor,
) -> torch.Tensor:
    tau = timestep.reshape(1).to(device=state.device, dtype=state.dtype)
    return (state - clean_action) / tau.view(-1, *([1] * (state.ndim - 1)))


def _resolve_lambda_schedule(
    noise_strength: float,
    noise_strength_schedule: Sequence[float] | None,
    num_steps: int,
) -> list[float]:
    """Per-step lambda^2 values; scalar noise_strength broadcasts to all steps."""
    if noise_strength_schedule is None:
        return [noise_strength**2] * num_steps
    schedule = [float(value) for value in noise_strength_schedule]
    if len(schedule) != num_steps:
        raise ValueError(f"`noise_strength_schedule` must have {num_steps} entries, got {len(schedule)}")
    for value in schedule:
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"`noise_strength_schedule` entries must be finite and non-negative, got {value}")
    return [value**2 for value in schedule]


def sag_coupling_speculative_sample(
    *,
    initial_state: torch.Tensor,
    timesteps: torch.Tensor,
    deltas: torch.Tensor,
    target_predictor: TargetVelocityFn,
    noise_strength: float,
    proposal_noise_generator: torch.Generator | None = None,
    acceptance_generator: torch.Generator | None = None,
    window_size: int = 4,
    cache_endpoint_velocity: bool = True,
    reuse_rejected_clean_action: bool = True,
    noise_strength_schedule: Sequence[float] | None = None,
) -> tuple[torch.Tensor, dict]:
    """Sample SAG-Coupling with frozen-clean-action drafts and maximal coupling.

    Candidates are verified in temporal order. The first rejection uses the
    reflected target transition and invalidates the remaining window. A fully
    accepted window can supply an exact endpoint-velocity cache. A rejected
    candidate can instead supply only the next window's draft clean-action
    estimate; the reflected state is still verified normally.
    """
    _validate_inputs(initial_state, timesteps, deltas)
    window_size = _validate_window_size(window_size)
    noise_strength = float(noise_strength)
    if not math.isfinite(noise_strength) or noise_strength <= 0:
        raise ValueError(f"Speculative SAG-Coupling requires positive `noise_strength`, got {noise_strength}")

    lambda_schedule = _resolve_lambda_schedule(noise_strength, noise_strength_schedule, timesteps.numel())
    if any(value == 0.0 for value in lambda_schedule):
        raise ValueError(
            "Speculative SAG-Coupling requires positive noise strength at every step. "
            "Use a positive last-step lambda, or remove the override to use the global value."
        )
    state = initial_state.to(dtype=torch.float32)
    step_index = 0
    velocity: torch.Tensor | None = None
    velocity_from_endpoint_cache = False
    reused_clean_action: torch.Tensor | None = None
    reused_clean_action_source: str | None = None
    stats = {
        "window_count": 0,
        "accepted_steps": 0,
        "rejected_steps": 0,
        "target_calls": 0,
        "target_steps": 0,
        "target_batch_sizes": [],
        "accepted_prefix_lengths": [],
        "window_advancements": [],
        "rejection_offsets": [],
        "reflection_count": 0,
        "cache_hits": 0,
        "cache_stores": 0,
        "cache_invalidations": 0,
        "delta_norms": [],
        "log_density_ratios": [],
        "theoretical_acceptance_probabilities": [],
        "actual_acceptances": [],
        "noise_scales": [],
        "state_dtype": str(state.dtype),
        "draft_mode": "frozen_clean_action",
        "reuse_rejected_clean_action": bool(reuse_rejected_clean_action),
        "window_start_sources": [],
        "reused_clean_action_starts": 0,
    }

    while step_index < timesteps.numel():
        if reused_clean_action is not None:
            start_source = reused_clean_action_source or "rejected_candidate_clean_action"
            stats["reused_clean_action_starts"] += 1
        elif velocity is None:
            velocity = _target_velocity(
                target_predictor,
                state,
                timesteps[step_index : step_index + 1].to(device=state.device, dtype=state.dtype),
                stats,
            )
            start_source = "fresh_target_velocity"
        elif velocity_from_endpoint_cache:
            stats["cache_hits"] += 1
            start_source = "endpoint_velocity_cache"
        else:
            start_source = "fresh_target_velocity"
        velocity_from_endpoint_cache = False
        stats["window_start_sources"].append(start_source)

        if reused_clean_action is not None:
            clean_action = reused_clean_action
        else:
            if velocity is None:
                raise AssertionError("Missing target velocity at exact clean-action start.")
            clean_action = _clean_action_estimate(
                state,
                timesteps[step_index : step_index + 1],
                velocity,
            )

        window_steps = min(window_size, timesteps.numel() - step_index)
        candidate_states: list[torch.Tensor] = []
        draft_means: list[torch.Tensor] = []
        draft_noises: list[torch.Tensor] = []
        noise_scales: list[torch.Tensor] = []
        predecessor = state
        for offset in range(window_steps):
            if offset > 0 or reused_clean_action is not None:
                draft_velocity = _clean_action_draft_velocity(
                    predecessor,
                    timesteps[step_index + offset : step_index + offset + 1],
                    clean_action,
                )
            else:
                # Reusing the exact start value makes the first draft/target
                # transition identical when an accurate start cache exists.
                draft_velocity = velocity
            mean, sigma = _sag_coupling_transition_mean(
                predecessor,
                draft_velocity,
                timesteps[step_index + offset],
                deltas[step_index + offset],
                lambda_schedule[step_index + offset],
            )
            noise = _draw_noise(predecessor, proposal_noise_generator)
            candidate = mean + sigma * noise
            draft_means.append(mean)
            draft_noises.append(noise)
            noise_scales.append(sigma)
            candidate_states.append(candidate)
            predecessor = candidate

        has_next_window = step_index + window_steps < timesteps.numel()
        query_endpoint_velocity = has_next_window and (cache_endpoint_velocity or reuse_rejected_clean_action)
        target_start_velocity_is_queried = velocity is None
        queried_states = [state] if target_start_velocity_is_queried else []
        queried_timesteps = [timesteps[step_index : step_index + 1]] if target_start_velocity_is_queried else []
        candidate_predecessors = candidate_states[:-1]
        queried_states.extend(candidate_predecessors)
        queried_timesteps.extend(
            timesteps[step_index + 1 : step_index + 1 + len(candidate_predecessors)].reshape(-1, 1).unbind(0)
        )
        if query_endpoint_velocity:
            queried_states.append(candidate_states[-1])
            queried_timesteps.append(timesteps[step_index + window_steps : step_index + window_steps + 1])

        queried_velocities: torch.Tensor | None = None
        if queried_states:
            queried_velocities = _target_velocity(
                target_predictor,
                torch.cat(queried_states, dim=0),
                torch.cat(queried_timesteps, dim=0).to(device=state.device, dtype=state.dtype),
                stats,
            )

        queried_offset = 0
        if target_start_velocity_is_queried:
            if queried_velocities is None:
                raise AssertionError("Missing target velocity for reused clean-action start.")
            target_start_velocity = queried_velocities[:1]
            queried_offset = 1
        else:
            if velocity is None:
                raise AssertionError("Missing target velocity at exact start.")
            target_start_velocity = velocity

        target_velocities = [target_start_velocity]
        if candidate_predecessors:
            if queried_velocities is None:
                raise AssertionError("Missing target velocities for speculative predecessors.")
            target_velocities.extend(
                queried_velocities[queried_offset + offset : queried_offset + offset + 1]
                for offset in range(len(candidate_predecessors))
            )
        endpoint_velocity = (
            queried_velocities[queried_offset + window_steps - 1 : queried_offset + window_steps]
            if query_endpoint_velocity and queried_velocities is not None
            else None
        )

        predecessors = [state, *candidate_states[:-1]]
        target_means = []
        for offset, predecessor in enumerate(predecessors):
            mean, _ = _sag_coupling_transition_mean(
                predecessor,
                target_velocities[offset],
                timesteps[step_index + offset],
                deltas[step_index + offset],
                lambda_schedule[step_index + offset],
            )
            target_means.append(mean)

        delta_norms: list[float] = []
        log_ratios: list[float] = []
        theoretical_probabilities: list[float] = []
        actual_acceptances: list[bool] = []
        accepted_prefix_length = 0
        advancement = window_steps
        rejected = False

        for offset in range(window_steps):
            sigma_f32 = noise_scales[offset].float()
            delta_vector = (draft_means[offset].float() - target_means[offset].float()) / sigma_f32
            noise_f32 = draft_noises[offset].float()
            delta_norm = torch.linalg.vector_norm(delta_vector.reshape(-1))
            delta_norm_value = float(delta_norm.detach().item())
            log_ratio = -torch.sum(noise_f32 * delta_vector) - 0.5 * torch.sum(delta_vector.square())
            log_ratio_value = float(log_ratio.detach().item())
            theoretical_probability = 2.0 * torch.special.ndtr(-0.5 * delta_norm)
            theoretical_probability_value = float(theoretical_probability.detach().item())

            if delta_norm_value == 0.0:
                accepted = True
            else:
                log_uniform = torch.log(_draw_uniform(state, acceptance_generator))
                accepted = bool((log_uniform <= torch.minimum(log_ratio, torch.zeros_like(log_ratio))).item())

            delta_norms.append(delta_norm_value)
            log_ratios.append(log_ratio_value)
            theoretical_probabilities.append(theoretical_probability_value)
            actual_acceptances.append(accepted)
            stats["noise_scales"].append(float(sigma_f32.detach().item()))

            if accepted:
                state = candidate_states[offset]
                accepted_prefix_length += 1
                stats["accepted_steps"] += 1
                continue

            if delta_norm_value == 0.0:
                raise AssertionError("Equal Gaussian transitions must always be accepted.")
            unit_delta = delta_vector / delta_norm
            reflected_noise = noise_f32 - 2.0 * unit_delta * torch.sum(unit_delta * noise_f32)
            state = target_means[offset].float() + sigma_f32 * reflected_noise
            stats["rejected_steps"] += 1
            stats["reflection_count"] += 1
            stats["rejection_offsets"].append(offset)
            advancement = offset + 1
            rejected = True
            next_step_index = step_index + advancement
            if reuse_rejected_clean_action and next_step_index < timesteps.numel():
                rejected_velocity = target_velocities[offset + 1] if offset + 1 < window_steps else endpoint_velocity
                if rejected_velocity is None:
                    raise AssertionError("A nonterminal rejected candidate must have a target velocity to reuse.")
                reused_clean_action = _clean_action_estimate(
                    candidate_states[offset],
                    timesteps[next_step_index : next_step_index + 1],
                    rejected_velocity,
                )
                reused_clean_action_source = "rejected_candidate_clean_action"
            else:
                reused_clean_action = None
                reused_clean_action_source = None
            break

        stats["delta_norms"].append(delta_norms)
        stats["log_density_ratios"].append(log_ratios)
        stats["theoretical_acceptance_probabilities"].append(theoretical_probabilities)
        stats["actual_acceptances"].append(actual_acceptances)
        stats["accepted_prefix_lengths"].append(accepted_prefix_length)
        stats["window_advancements"].append(advancement)
        step_index += advancement

        if rejected:
            if endpoint_velocity is not None:
                stats["cache_invalidations"] += 1
            velocity = None
        elif endpoint_velocity is not None and cache_endpoint_velocity:
            velocity = endpoint_velocity
            velocity_from_endpoint_cache = True
            reused_clean_action = None
            reused_clean_action_source = None
            stats["cache_stores"] += 1
        else:
            velocity = None
            reused_clean_action = None
            reused_clean_action_source = None

    return state, stats


def sag_residual_sample(
    *,
    initial_state: torch.Tensor,
    timesteps: torch.Tensor,
    deltas: torch.Tensor,
    target_predictor: TargetVelocityFn,
    residual_threshold: float,
    initial_velocity: torch.Tensor | None = None,
    window_size: int = 4,
) -> tuple[torch.Tensor, dict]:
    """Integrate the deterministic PI0.5 Euler flow with SAG-Residual windows."""
    _validate_inputs(initial_state, timesteps, deltas)
    window_size = _validate_window_size(window_size)
    threshold = float(residual_threshold)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError(f"`residual_threshold` must be finite and non-negative, got {residual_threshold}")
    if initial_velocity is not None and initial_velocity.shape != initial_state.shape:
        raise ValueError(
            "`initial_velocity` must have the same shape as `initial_state`, "
            f"got {tuple(initial_velocity.shape)} vs {tuple(initial_state.shape)}"
        )

    state = initial_state
    velocity = initial_velocity
    step_index = 0
    stats = {
        "window_count": 0,
        "accepted_steps": 0,
        "rejected_steps": 0,
        "target_calls": 0,
        "target_steps": 0,
        "target_batch_sizes": [],
        "residuals": [],
        "window_advancements": [],
        "accepted_prefix_lengths": [],
    }

    if velocity is None:
        velocity = _target_velocity(
            target_predictor,
            state,
            timesteps[:1].to(device=state.device, dtype=state.dtype),
            stats,
        )

    while step_index < timesteps.numel():
        remaining = timesteps.numel() - step_index
        stats["window_count"] += 1

        if remaining == 1:
            candidate = state + deltas[step_index].to(state) * velocity
            target_velocity = _target_velocity(
                target_predictor,
                state,
                timesteps[step_index : step_index + 1].to(device=state.device, dtype=state.dtype),
                stats,
            )
            target_state = state + deltas[step_index].to(state) * target_velocity
            residual = torch.linalg.vector_norm((candidate - target_state).reshape(-1))
            residual_value = float(residual.detach().item())
            stats["residuals"].append([residual_value])
            if residual_value <= threshold:
                state = candidate
                stats["accepted_steps"] += 1
                stats["accepted_prefix_lengths"].append(1)
            else:
                state = target_state
                stats["rejected_steps"] += 1
                stats["accepted_prefix_lengths"].append(0)
            velocity = target_velocity
            stats["window_advancements"].append(1)
            step_index += 1
            continue

        window_steps = min(window_size, remaining)
        candidates: list[torch.Tensor] = []
        predecessor = state
        for offset in range(window_steps):
            candidate = predecessor + deltas[step_index + offset].to(state) * velocity
            candidates.append(candidate)
            predecessor = candidate

        target_predecessors = [state, *candidates[:-1]]
        target_states = torch.cat(target_predecessors, dim=0)
        target_times = timesteps[step_index : step_index + window_steps].to(
            device=state.device,
            dtype=state.dtype,
        )
        target_velocities = _target_velocity(target_predictor, target_states, target_times, stats)

        target_states_after_step = [
            target_predecessors[offset] + deltas[step_index + offset].to(state) * target_velocities[offset : offset + 1]
            for offset in range(window_steps)
        ]
        residuals = [
            float(
                torch.linalg.vector_norm((candidates[offset] - target_states_after_step[offset]).reshape(-1))
                .detach()
                .item()
            )
            for offset in range(window_steps)
        ]
        stats["residuals"].append(residuals)

        advancement = window_steps
        accepted_prefix_length = 0
        for offset, residual in enumerate(residuals):
            if residual <= threshold:
                stats["accepted_steps"] += 1
                accepted_prefix_length += 1
                continue

            state = target_states_after_step[offset]
            velocity = target_velocities[offset : offset + 1]
            stats["rejected_steps"] += 1
            advancement = offset + 1
            break
        else:
            state = candidates[-1]
            velocity = target_velocities[-1:]

        stats["window_advancements"].append(advancement)
        stats["accepted_prefix_lengths"].append(accepted_prefix_length)
        step_index += advancement

    return state, stats
