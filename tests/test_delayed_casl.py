from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from cognitive_ultrasound import delayed_casl as delay


class Trace:
    def __init__(self):
        self.calls = []
        rng = SimpleNamespace(PRNGKey=lambda seed: (seed,), fold_in=lambda key, i: (*key, i))
        self.jax = SimpleNamespace(random=rng)

    def reset(self, seed):
        self.frame = 0

    def observe(self, truth):
        t = self.frame
        self.frame += 1
        mask = np.zeros(112, dtype=bool)
        mask[t : t + 14] = True
        next_mask = np.roll(mask, 1)
        observations = np.where(mask[None, :, None], truth, 0)
        posterior = np.zeros((2, 112, 112, 3), dtype=np.float32)
        for slot in range(3):
            posterior[0, ..., slot] = t / 16 + slot / 64
            posterior[1, ..., slot] = -0.75
        return mask, observations, posterior, next_mask, np.zeros((112, 112)), 0.1, 0.2

    def posterior(self, observation, mask, key, initial=None):
        result = np.full((2, 112, 112, 3), len(self.calls) / 64, dtype=np.float32)
        self.calls.append((observation, mask, key, initial, result))
        return result, 0.05


def test_online_readouts_use_same_target_and_original_particle():
    truth = np.linspace(-0.9, -0.1, 10, dtype=np.float32)[:, None, None, None]
    truth = np.broadcast_to(truth, (10, 112, 112, 1))
    model = Trace()
    state, rows = delay.online(model, truth, 123)
    assert model.frame == len(truth)
    assert state["readout_valid"].sum(axis=1).tolist() == [10, 9, 8]
    for lag in range(3):
        assert state["readouts"][lag, 3, 0, 111, 0] == (3 + lag) / 16 + (2 - lag) / 64
        assert state["readouts"][lag, 3, 0, 3, 0] == truth[3, 0, 3, 0]
    assert {r["available_at"] for r in rows if r["arm"] == "late2" and r["frame"] == 3} == {5}


def test_ablations_mask_inactive_channels_and_e_only_gets_its_own_prior(tmp_path):
    truth = np.broadcast_to(np.arange(10, dtype=np.float32)[:, None, None, None] / 16, (10, 112, 112, 1))
    model = Trace()
    state, rows = delay.online(model, truth, 456)
    assert delay.target_indices(10) == [2, 4, 5, 7]
    with pytest.raises(ValueError):
        delay.target_indices(6)
    ablations, extra = delay.controlled(model, truth, state, [4], 456)
    a, b, c, d, first, last = model.calls
    assert len({entry[2] for entry in (a, b, c, d, last)}) == 1
    assert first[2] != a[2]
    for entry, enabled in zip((a, b, c, d), delay.CONTEXTS.values()):
        y, mask, _, initial, _ = entry
        assert initial is None
        assert tuple(mask.any(axis=(0, 1))) == enabled
        assert not y[mask == 0].any()
        np.testing.assert_array_equal(y[..., 1:2], state["observation"][4])
    assert last[3] is first[4]
    np.testing.assert_array_equal(last[0], d[0])
    np.testing.assert_array_equal(first[0][..., 0:1], state["observation"][2])
    assert [r["wait_frames"] for r in extra] == [0, 0, 1, 1, 1]
    assert [r["observed_max_error"] for r in extra] == [0] * 5
    delay.save_h5(tmp_path / "trace.h5", state, ablations)
    with h5py.File(tmp_path / "trace.h5") as h5:
        assert h5["online/posterior"].shape == (10, 2, 112, 112, 3)
    delay.emit_sample(tmp_path / "example.png", truth, state, ablations)
    delay.summarize(tmp_path, [dict(case="fixture", rows=rows + extra, wall_s=1)], wall_s=2)
    assert (tmp_path / "summary.json").is_file()


def test_explicit_target_mask_keeps_acquired_zero():
    shape = (112, 112, 1)
    mask = np.arange(112) == 1
    raw, observed = np.ones(shape), np.zeros(shape)
    assert delay.project(raw, observed, mask, official=True)[0, 1, 0] == 1
    assert delay.project(raw, observed, mask, official=False)[0, 1, 0] == 0
