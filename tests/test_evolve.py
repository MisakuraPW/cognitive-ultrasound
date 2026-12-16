import numpy as np
import torch
from dataclasses import dataclass
from types import SimpleNamespace
from cognitive_ultrasound.student_flow import StudentFlow
from cognitive_ultrasound.predict_core import reveal, trajectory, packed
from cognitive_ultrasound.evolve_gpu import analyze, roll, change, joint
from cognitive_ultrasound.evolve_metrics import matches
from cognitive_ultrasound.evolve_casl import paired


def setup_module():
    torch.manual_seed(123)
    torch.set_num_threads(2)


def test_tensor_controls():
    z = torch.randn(5, 4, 56, 112)
    v = change(z, "shuffle")
    assert torch.equal(z.sort(1).values, v.sort(1).values)
    assert not torch.equal(z, v)
    for mode in ["depth", "angle", "center", "spread"]:
        assert change(z, mode).shape == z.shape
    assert torch.allclose(change(z, "spread").mean(1), z.mean(1), atol=1e-6)
    assert joint(torch.zeros_like(z)).sum(1).tolist() == [14] * 5
    a = joint(v).numpy()
    assert matches(a, a)["neighbor"] == 14


@torch.no_grad()
def test_short_frozen():
    x = torch.randn(10, 112, 112)
    m = torch.arange(112)[None] % 8 == 0
    init = [torch.randn(1, 2, 112, 112), m, reveal(x[:1], m)]
    model = StudentFlow("a-small", stable=True).eval()
    z, b, _ = trajectory(model, x, init, "fixture")
    assert torch.allclose(
        model.scores(packed(model, z)),
        model.scores(packed(model, change(z, "shuffle"))),
        atol=1e-5,
    )
    u, _, p = roll(model, x, init, "fixture", "global", True, b)
    assert torch.allclose(z, u.flip(1), atol=3e-5)
    changed = x.clone()
    changed[3:] = 0
    assert torch.equal(
        roll(model, changed, init, "fixture", "top")[2][:3],
        roll(model, x, init, "fixture", "top")[2][:3],
    )
    rows, paths = analyze(dict(f0=model, f2=model), x, init, "fixture", b, b, b)
    assert all(np.all(v.sum(1) == 14) for v in paths.values())
    assert len(rows) >= 30


@dataclass
class State:
    seed: np.ndarray
    memory: list


class Stub:
    def __init__(self):
        self.adapter = self
        self.jax = SimpleNamespace(random=SimpleNamespace(fold_in=lambda a, b: a + b))

    def restore(self, cold):
        self.state = State(np.array([1, 2]), [0])

    def clone(self):
        return State(self.state.seed.copy(), self.state.memory.copy())

    def step(self, y, m, force, collect_action):
        assert len(self.state.memory) == int(y[0, m, 0][0])
        self.state.memory.append(1)
        self.state.seed += 1
        return y, np.roll(m, 1), 0, 0.01


def test_common_prefix():
    m = np.arange(112) % 8 == 0
    x = np.broadcast_to(
        np.arange(10, dtype="f")[:, None, None, None], (10, 112, 112, 1)
    )
    rows = paired(
        Stub(), x, dict(mask=m, measurement=x[0]), dict(f0=np.tile(m, (10, 1)))
    )
    assert len(set(r["t"] for r in rows)) == 4
    assert all(r["common_delta"] == 0 for r in rows)


def test_boundary_and_case_unit():
    from cognitive_ultrasound.evolve_casl import neighbor
    from cognitive_ultrasound.evolve_report import paired_cases, aggregate

    m = np.zeros(112, bool)
    m[::10] = True
    m[-3:] = True
    assert m.sum() == 14
    moved = neighbor(m)
    assert moved.sum() == 14 and not moved[0] and moved[111]
    rows = [
        dict(t=i, group=g, psnr=i + (g == "f0"), mae=0.1, ssim=0.2)
        for i in range(4)
        for g in ("f0", "casl")
    ]
    summary = aggregate(paired_cases("n", rows))
    assert summary["f0"]["psnr_minus_casl"]["mean"] == 1
    assert summary["f0"]["psnr_minus_casl"]["n"] == 1
