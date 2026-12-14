import numpy as np
import torch
import pytest
from cognitive_ultrasound.coupled_cache import prepare as cache
from cognitive_ultrasound.student_flow import StudentFlow
from cognitive_ultrasound.predict_core import FutureFlow, reveal
from cognitive_ultrasound.coupled_run import (
    blend,
    inputs,
    windows,
    schedule,
    fit_value,
    benchmark,
    prepare,
    ARMS,
    DYNAMIC,
    atomic_json,
)
from cognitive_ultrasound.forecast_tables import main


def test_low():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 112, 112, 3))
    a = rng.normal(size=(56, 112))
    y = blend(x, a, np.ones_like(a), np)
    np.testing.assert_array_equal(x[..., :2], y[..., :2])
    np.testing.assert_allclose(
        y[..., 2].reshape(2, 56, 2, 112).mean(2), np.stack([a, a]), atol=1e-7
    )
    np.testing.assert_allclose(
        y[:, 1::2, :, 2] - y[:, ::2, :, 2],
        x[:, 1::2, :, 2] - x[:, ::2, :, 2],
        atol=1e-7,
    )


def test_schedule():
    a = np.arange(63)
    for i in range(63):
        b = a.copy()
        b[i + 1 :] *= -1
        assert np.array_equal(schedule(a, 4)[: i + 1], schedule(b, 4)[: i + 1])
        assert schedule(b, 4).sum() == 31 * 8 + 32 * 4


def test_filter():
    torch.set_num_threads(2)
    torch.manual_seed(104)
    x = torch.randn(9, 112, 112)
    m = (torch.arange(112) % 8 == 0)[None]
    init = [torch.randn(1, 2, 112, 112), m, reveal(x[:1], m)]
    net = StudentFlow("a-small", stable=True).eval()
    head = FutureFlow(8).eval()
    a = cache(net, head, x, init, "c")
    x[5:] *= -1
    b = cache(net, head, x, init, "c")
    for k, limit in (("mask", 6), ("prior", 6), ("z", 5), ("features", 5)):
        np.testing.assert_array_equal(a[k][:limit], b[k][:limit])


class FakeSolver:
    compilation = {}

    @staticmethod
    def transition(history):
        history = np.stack(history[-4:], axis=1)
        assert history.shape == (2, 4, 112, 112, 1)
        return history[:, -1, ..., 0]

    def run(self, k, args, batch=1):
        obs, mask, x, key, anchor, amount = args
        assert x.dtype == np.float32 and amount.dtype == np.float32
        assert obs.shape == mask.shape and (obs * (1 - mask) == 0).all()
        if batch == 3:
            assert k == 4 and x.shape == (3, 2, 112, 112, 3)
        return x * 0.9 + obs[..., None, :, :, :] * 0.1

    class jax:
        @staticmethod
        def devices():
            return [
                type("Device", (), dict(memory_stats=lambda: dict(peak_bytes=1000)))
            ]


def test_all_arms(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    rng = np.random.default_rng(14)
    z = rng.normal(size=(64, 4, 56, 112)).astype("f")
    m = np.arange(112)[None] % 8 == np.arange(64)[:, None] % 8
    truth = rng.uniform(-1, 1, size=(64, 112, 112, 1)).astype("f")
    a = dict(
        z=z,
        mask=m,
        mean=z.mean(1),
        sd=z.std(1),
        prior=z,
        features=rng.normal(size=(64, 5)),
        obs=truth[..., 0] * m[:, None],
        keys=np.zeros((63, 2)),
        forecast_s=1.0,
        action_s=np.ones(62),
    )
    assert (
        inputs(a, 1)[1][..., 0].sum() == 0
        and inputs(a, 1)[1][..., 1:].sum() == 14 * 112 * 2
    )
    assert not windows(a, 1)[..., 0].any()
    old = windows(a, 3)
    for k in ("uniform", "confidence", "permute"):
        amount = prepare(a, 4, old, 0, k, None, None)[-1]
        assert not amount[:, m[4]].any()
        assert np.isclose(amount.sum(), 0.12 * 56 * 98)
    cold = dict(resume_posterior_samples=old, seconds=0.5, prediction=truth[0])
    lock = dict(cases=["c"])
    for name, row in [
        ("fm/c.json", dict(seconds=0.01)),
        ("pilot.json", {}),
        ("calibration.json", {}),
        ("model_run.json", lock),
    ]:
        atomic_json(tmp_path / name, row)
    (tmp_path / "protocol.md").write_text("test")
    q = benchmark(
        tmp_path,
        lock,
        "c",
        FakeSolver(),
        fit_value(a["features"], rng.normal(size=64)),
        lambda n: (a, cold, truth),
    )
    for key in (*ARMS, *DYNAMIC):
        assert q["metrics"][key]["lines"] == 14
    assert q["metrics"]["batch"]["serial_rms"] == 0
    assert q["metrics"]["official_late1"]["targets"] == 62
    main(tmp_path, "coupled")
    assert (tmp_path / "complete.json").is_file()
