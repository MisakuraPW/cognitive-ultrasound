import numpy as np
from cognitive_ultrasound.belief_motion import analyze, accum, split_gain, summary


def test_coefficients():
    x = np.arange(15.0)[:, None]
    assert accum(x, 4) == 4 and accum(x % 2, 4) == 0
    r = split_gain(x, x * 0.3, x * 0.7)
    assert np.isclose(r["total"], 1) and np.isclose(r["new"], 0.7)


def test_teacher():
    rng = np.random.default_rng(43)
    x = rng.normal(size=(52, 112, 112)).astype("f")
    m = np.tile(np.arange(112) % 8 == 0, (len(x), 1))
    a = dict(
        mask=m,
        measurements=x.swapaxes(1, 2)[m].reshape(len(x), 14, 112),
        posterior=np.stack([x + 0.2, x - 0.2], 1),
        raw_scores=rng.random(m.shape),
    )
    metrics, traces = analyze(x, a, np.ones(1))
    stats = summary(metrics)
    assert stats["axis/image/back_fit/1"]["corr"]["mean"] > 0.9999
    assert len(metrics["curve"]) == 7 and len(metrics["gain"]) == 16
    assert np.isclose(metrics["curve"][0]["cm"], 1)
    assert np.allclose(traces["image_x"], traces["image_m"], atol=1e-5)
