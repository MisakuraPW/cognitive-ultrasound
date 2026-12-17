import torch
import numpy as np
import pytest
from cognitive_ultrasound.cross_lock import plan, ARMS, BACK
from cognitive_ultrasound.cross_fm import simulate, permutation, perm, roll
from cognitive_ultrasound.cross_casl import replay
from cognitive_ultrasound.cross_report import (
    metric_series,
    bootstrap,
    summarize_case,
    gaps,
)
from cognitive_ultrasound.student_flow import StudentFlow
from cognitive_ultrasound.predict_core import reveal, trajectory


def test_manifest():
    _, full, new = plan()
    assert len(new) == 64 and not set(new) & set(full[:204])


def test_p():
    x = torch.randn(1, 4, 56, 112)
    for k in [1, 4, 16, 112]:
        p = permutation(x.device, "n", 7, k)
        assert torch.equal(x, perm(perm(x, p), p.argsort(1)))
        assert torch.equal(p[..., ::k].repeat_interleave(k, -1), p)


@torch.no_grad()
def test_flow():
    torch.manual_seed(20)
    torch.set_num_threads(2)
    x = torch.randn(8, 112, 112)
    m = torch.arange(112)[None] % 8 == 0
    init = [torch.randn(1, 2, 112, 112), m, reveal(x[:1], m)]
    model = StudentFlow("a-small", stable=True).eval()
    r = simulate(model, x, init, "n")
    assert np.array_equal(r["II"], r["PI"]) and np.array_equal(r["IP"], r["PP"])
    assert np.array_equal(r["II"], trajectory(model, x, init, "n")[1].numpy())
    assert all((r[k].sum(1) == 14).all() for k in ARMS)
    assert r["global_error"] < 2e-4
    altered = x.clone()
    altered[3:] += 4
    altered[1:3] += torch.tensor(~r["PP"][1:3])[:, None] * 5
    assert np.array_equal(
        r["PP"][:4], roll(model, altered, init, "n", "PP")[1][:4].numpy()
    )


def test_back():
    class Engine:
        def __init__(self):
            self.adapter = self

        def restore(self, a):
            self.state = self
            self.seed = np.arange(2)

        def step(self, y, pick, force, collect_action):
            self.seed = self.seed + 1
            return y, np.roll(pick, 1), 0, 1

    x = np.ones((8, 112, 112, 1), "f") * 0.1
    m = np.arange(112) % 8 == 0
    a = dict(mask=m, prediction=x[0], next_mask=m)
    arms = {
        k: replay(Engine(), x, a, None if k == "official" else np.tile(m, (len(x), 1)))
        for k in BACK
    }
    assert all(np.array_equal(v["keys"], arms["II"]["keys"]) for v in arms.values())
    series = metric_series(x, arms)
    series = {"casl/" + k: v for k, v in series.items()}
    for i, g in enumerate(ARMS):
        series["fm/" + g] = [dict(mae=i, crps=i, sd=i)] * 7
    rows, frames = summarize_case("a", series, {})
    assert len(frames) == 7 * 15
    d = bootstrap(rows)
    assert d["all/effect/total"]["crps"]["mean"] == 3
    assert d["all/effect/interaction"]["crps"]["mean"] == 0
    assert d["all/backend/II-official"]["psnr"]["n"] == 1
    assert gaps(np.tile(m, (20, 1)))["longest"] == 20
