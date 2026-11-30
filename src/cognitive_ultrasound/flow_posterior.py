"""Frozen Zea flow posterior sampling with measurements on the original CASL grid."""

import math
import time
from functools import partial

import numpy as np

BUDGET = 14
PARTICLES = 2
NATIVE = (112, 112, 3)
MODEL = (224, 112, 3)
COLD_STEPS = 500
WARM_STEPS = 50
OMEGA = 10.0


def warm_schedule(min_signal, max_signal):
    """Match the cosine warm state's noise/signal ratio on a native linear grid."""
    angle = math.acos(max_signal) + 0.1 * (math.acos(min_signal) - math.acos(max_signal))
    ratio = math.tan(angle)
    target_time = ratio / (1.0 + ratio)
    total = round(WARM_STEPS / target_time)
    return {
        "steps": WARM_STEPS, "total_grid_steps": total, "initial_step": total - WARM_STEPS,
        "start_t": WARM_STEPS / total, "end_t": 0.0, "target_start_t": target_time,
        "diffusion_warm_noise_signal": ratio,
        "flow_warm_noise_signal": WARM_STEPS / (total - WARM_STEPS),
    }


def pool_depth(data):
    """Restrict the internal fine grid to 112 original depth bins."""
    return 0.5 * (data[..., ::2, :, :] + data[..., 1::2, :, :])


def forward(data, mask):
    return pool_depth(data) * mask


def transpose(data, mask, array_api=np):
    return array_api.repeat(0.5 * data * mask, 2, axis=-3)


def measure(frame, lines):
    return np.where(lines[None, :, None], frame, 0).astype(np.float32, copy=False)


def shift_window(history, current):
    return np.concatenate((history[..., 1:], current), axis=-1)


def readout(posterior, delay, measured, lines):
    slot = 2 - delay
    return np.where(lines[None, :, None], measured, posterior[0, ..., slot:slot + 1])


class FlowPosterior:
    def __init__(self, preset, schedule):
        import jax
        import jax.numpy as jnp
        import keras
        from zea.agent.selection import GreedyEntropy
        from zea.internal.operators import Operator
        from zea.models.flow_matching import FlowMatchingModel

        if jax.default_backend() != "gpu" or keras.backend.backend() != "jax":
            raise RuntimeError("Flow comparison requires the isolated CUDA JAX environment")
        jax.config.update("jax_default_matmul_precision", "highest")
        keras.mixed_precision.set_global_policy("float32")
        self.jax, self.jnp, self.schedule = jax, jnp, schedule

        class OriginalGrid(Operator):
            def forward(self, data, mask):
                return forward(data, mask)

            def transpose(self, data, mask):
                return transpose(data, mask, jnp)

            def __str__(self):
                return "A = original angle mask after depth-pair averaging"

        self.model = FlowMatchingModel.from_preset(
            str(preset), operator=OriginalGrid(),
            guidance={"name": "dps", "params": {"disable_jit": True}},
        )
        if (tuple(self.model.input_shape), tuple(self.model.input_range),
                self.model.min_t, self.model.max_t) != (MODEL, (-1, 1), 0.0, 1.0):
            raise ValueError("Unexpected published flow preset contract")

        # The public wrapper broadcasts y to model.input_shape. Use the native
        # conditional loop underneath it so y stays on the measurement grid.
        # Vmap independent single-particle L2 gradients, as in official CASL.
        def sample_one(y, mask, key, previous, *, steps, start):
            noise_key, loop_key = jax.random.split(key)
            noise = jax.random.normal(noise_key, (1, *MODEL), dtype=jnp.float32)
            initial = None if previous is None else previous[None]
            return self.model.reverse_conditional_diffusion(
                measurements=y[None], initial_noise=noise, diffusion_steps=steps,
                initial_step=start, initial_samples=initial, seed=loop_key,
                stochastic_sampling=False, track_progress_type=None, mask=mask[None],
                omega=OMEGA,
            )[0]

        def batch(y, mask, key, previous, *, steps, start):
            solve = partial(sample_one, steps=steps, start=start)
            keys = jax.random.split(key, PARTICLES)
            axes = (None, None, 0, 0 if previous is not None else None)
            posterior = jax.vmap(solve, in_axes=axes)(y, mask, keys, previous)
            return posterior, pool_depth(posterior)

        self.cold = jax.jit(partial(batch, steps=COLD_STEPS, start=0))
        self.warm = jax.jit(partial(
            batch, steps=schedule["total_grid_steps"], start=schedule["initial_step"],
        ))
        policy = GreedyEntropy(
            n_actions=BUDGET, n_possible_actions=112, img_width=112, img_height=112,
            entropy_sigma=1.0,
        )
        self.select = jax.jit(lambda particles: policy.sample(particles[None, ..., -1])[0][0])

    def validate_guidance(self, observed, lines, seed):
        """Check the actual preset, the operator adjoint and native input gradient."""
        jax, jnp = self.jax, self.jnp
        key = jax.random.PRNGKey(seed)
        x = jax.random.normal(key, (1, *MODEL), dtype=jnp.float32)
        mask = jnp.zeros((1, *NATIVE), dtype=bool).at[0, :, :, -1].set(lines[None, :])
        y = jnp.zeros((1, *NATIVE), dtype=jnp.float32).at[0, ..., -1].set(observed[..., 0])
        t = jnp.full((1, 1, 1, 1), self.schedule["start_t"], dtype=jnp.float32)
        operator = self.model.operator
        ax = operator.forward(x, mask)
        lhs, rhs = map(float, (jnp.vdot(ax, y), jnp.vdot(x, operator.transpose(y, mask))))
        if not math.isclose(lhs, rhs, rel_tol=1e-5, abs_tol=1e-4):
            raise ValueError("The depth restriction and mask failed the adjoint check")

        def guide(x, y):
            grad, (loss, _) = self.model.guidance_fn(
                x, measurements=y, noise_rates=t, signal_rates=1.0 - t, mask=mask, omega=OMEGA,
            )
            return grad, loss

        guide = jax.jit(guide)
        gradient, loss = guide(x, y)
        unmeasured_zero = bool(jnp.all(jnp.where(mask, 0, ax) == 0))
        gradient_norm = float(jnp.linalg.norm(gradient))
        if not (unmeasured_zero and math.isfinite(float(loss)) and
                math.isfinite(gradient_norm) and gradient_norm > 0):
            raise FloatingPointError("Native FlowMatching DPS gradient is not usable")
        return {"gradient_l2": gradient_norm, "loss": float(loss), "adjoint_error": abs(lhs - rhs),
                "unmeasured_operator_zero": unmeasured_zero}

    def frame(self, y, mask, seed, previous, own):
        jax, jnp = self.jax, self.jnp
        y, mask = jax.block_until_ready((jnp.asarray(y), jnp.asarray(mask)))
        start = time.perf_counter()
        solve = self.cold if previous is None else self.warm
        particles, native = jax.block_until_ready(solve(y, mask, seed, previous))
        sample_s = time.perf_counter() - start
        next_lines = jax.block_until_ready(self.select(native)) if own else None
        core_s = time.perf_counter() - start
        native = np.asarray(native)
        if native.shape != (PARTICLES, *NATIVE) or not np.isfinite(native).all():
            raise FloatingPointError("Invalid flow posterior on the original grid")
        spread = float(np.abs(native[0, ..., -1] - native[1, ..., -1]).mean())
        if spread <= 1e-6:
            raise FloatingPointError("Flow particles collapsed on the original grid")
        next_lines = np.asarray(next_lines, dtype=bool) if own else None
        if own and (next_lines.shape != (112,) or np.count_nonzero(next_lines) != BUDGET):
            raise ValueError("Flow entropy selector did not return 14 distinct lines")
        return particles, native, next_lines, sample_s, core_s, spread


def trajectory(model, mode, seed, lines, observed, truth=None, progress=None):
    """Causal recursion. Fixed replay receives only recorded measurements."""
    jax = model.jax
    own = mode == "own"
    frames = len(lines)
    previous = None
    window = np.zeros(NATIVE, np.float32)
    mask = np.zeros((1, 112, 3), bool)
    projections = np.zeros((3, frames, 112, 112, 1), dtype=np.float32)
    acquired = np.zeros_like(lines)
    values = np.zeros_like(observed)
    times = np.empty((frames, 4), dtype=np.float64)
    spread = np.empty(frames, dtype=np.float64)
    sequence_key = jax.random.PRNGKey(seed)
    next_lines = lines[0]
    for f in range(frames):
        tick = time.perf_counter()
        acquired[f] = next_lines if own else lines[f]
        values[f] = measure(truth[f], acquired[f]) if own else observed[f]
        window = shift_window(window, values[f])
        mask = shift_window(mask, acquired[f][None, :, None])
        key = jax.random.fold_in(sequence_key, f)
        previous, particle, next_lines, sample_s, core_s, spread[f] = model.frame(
            window, mask, key, previous, own,
        )
        path_s = time.perf_counter() - tick
        late_start = time.perf_counter()
        for delay in range(min(f, 2) + 1):
            t = f - delay
            projections[delay, t] = readout(particle, delay, values[t], acquired[t])
        times[f] = sample_s, core_s, path_s, time.perf_counter() - late_start
        if progress is not None and f in (0, 1, 7):
            progress(f + 1, sample_s, spread[f])
    return projections, acquired, values, times, spread
