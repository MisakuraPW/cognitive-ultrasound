import numpy as np
from cognitive_ultrasound.belief_evolution import (
    fields,
    select,
    sketch,
    fidelity,
    effects,
)


def test_exact_and_isolated_channels():
    rng = np.random.default_rng(107)
    raw = rng.random((9, 112)).astype("f")
    a = dict(
        posterior=rng.normal(size=(9, 2, 112, 112)).astype("f"),
        mask=np.roll(select(raw), 1, 0),
        raw_scores=raw,
        measurements=np.zeros((9, 14, 112), "f"),
    )
    x = fields(a)
    fit = {k: np.zeros((5, v[0].size), "f") for k, v in x.items()}
    rows = {r["group"]: r for r in fidelity(a, x, sketch(a), fit)}
    assert rows["score/raw"]["match"] == 14
    assert rows["dmean/raw"]["free_mae"] == 0
    assert "match" not in rows["spread/pc5"]
    assert rows["mean/static"]["motion"] < 1e-5
    old = effects(a, x, np.ones(9), np.ones(9), 407)
    assert next(r["count"] for r in old if r["group"] == "measured/hold") == 8 * 14
    a["posterior"][1::2] = a["posterior"][1::2, ::-1].copy()
    assert all(np.array_equal(x[k], v) for k, v in fields(a).items())
