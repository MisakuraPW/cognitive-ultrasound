import numpy as np
import pytest

from cognitive_ultrasound.flow_comparison import describe, until_ready, validate_observations
from cognitive_ultrasound.flow_posterior import (
    forward, measure, pool_depth, readout, shift_window, transpose, warm_schedule,
)


def test_original_grid_measurement_and_adjoint():
    rng = np.random.default_rng(42)
    fine = rng.normal(size=(2, 224, 112, 3))
    y = rng.normal(size=(2, 112, 112, 3))
    mask = np.zeros((1, 112, 3), dtype=bool)
    mask[:, ::8, 2] = True
    a = forward(fine, mask)
    assert a.shape == y.shape
    assert np.count_nonzero(a[..., :2]) == 0
    assert np.count_nonzero(a[..., 1::8, :]) == 0
    np.testing.assert_allclose(a[..., ::8, 2], pool_depth(fine)[..., ::8, 2])
    assert np.vdot(a, y) == pytest.approx(np.vdot(fine, transpose(y, mask)))


def test_original_grid_jax_gradient_has_no_inactive_slots():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    x = jnp.ones((224, 112, 3), dtype=jnp.float32)
    m = jnp.zeros((1, 112, 3), dtype=bool).at[:, ::8, 2].set(True)
    g = np.asarray(jax.grad(lambda v: jnp.square(forward(v, m)).sum())(x))
    assert np.count_nonzero(g[..., :2]) == 0
    assert np.count_nonzero(g[:, 1::8, :]) == 0
    np.testing.assert_array_equal(g[:, ::8, 2], 1)


def test_timing_and_warm_grid():
    s = warm_schedule(.02, .95)
    assert s["total_grid_steps"] - s["initial_step"] == s["steps"] == 50
    assert abs(s["target_start_t"] - s["start_t"]) < .002
    assert s["flow_warm_noise_signal"] == pytest.approx(s["diffusion_warm_noise_signal"], rel=.01)
    assert s["start_t"] > .3 and s["end_t"] == 0
    np.testing.assert_allclose(until_ready([1, 2, 3, 4], 0), [1, 2, 3, 4])
    np.testing.assert_allclose(until_ready([1, 2, 3, 4], 1), [3, 5, 7])
    np.testing.assert_allclose(until_ready([1, 2, 3, 4], 2), [6, 9])


def test_causal_window_and_projection_of_measured_zero():
    x = np.zeros((112, 112, 3), np.float32)
    for i in (1, 2, 3):
        x = shift_window(x, np.full((112, 112, 1), i, np.float32))
    np.testing.assert_array_equal(x[0, 0], [1, 2, 3])
    lines = np.zeros(112, dtype=bool)
    lines[::8] = True
    y = measure(np.zeros((112, 112, 1), np.float32), lines)
    particles = np.stack((x, x))
    for delay in range(3):
        out = readout(particles, delay, y, lines)
        assert np.all(out[:, lines] == 0)
        assert np.all(out[:, ~lines] == 3 - delay)


def test_archived_replay_rejects_mask_and_measurement_mismatch():
    truth = np.ones((4, 112, 112, 1), dtype=np.float32)
    masks = np.empty((4, 112), dtype=bool)
    for i in range(4):
        masks[i] = np.arange(112) % 8 == i
    values = np.where(masks[:, None, :, None], truth, 0)
    actions = np.roll(masks, -1, axis=0)
    valid = np.arange(4)[None, :] + np.arange(3)[:, None] < 4
    validate_observations(truth, masks, values, actions, valid)
    values[0, 0, 0, 0] = 0
    with pytest.raises(ValueError, match="Archived"):
        validate_observations(truth, masks, values, actions, valid)
    assert describe([-.10, .0, -.3, .1], minimize=True)["improved_cases"] == 2
