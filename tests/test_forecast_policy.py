import torch
import numpy as np
from cognitive_ultrasound.forecast_policy import (
    POLICIES,
    roll,
    metrics,
    swap,
    FutureFlow,
    trajectory,
    reveal,
    atomic_json,
    digest,
)
from cognitive_ultrasound.forecast_tables import main
from cognitive_ultrasound.student_flow import StudentFlow


@torch.no_grad()
def test_run(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    torch.manual_seed(11)
    torch.set_num_threads(2)

    class Light(torch.nn.Module):
        def forward(self, x, h, o, t):
            return x * 0.1 + o[..., :8] * 0.3

    net = StudentFlow("a-small", stable=True).eval()
    net.velocity = Light()
    head = FutureFlow(8)
    x = torch.randn(34, 112, 112)
    m = (torch.arange(112) % 8 == 0)[None]
    initial = [torch.randn(1, 2, 112, 112), m, reveal(x[:1], m)]
    values = {}
    base, mask, _ = trajectory(net, x, initial, "a")
    pred = trajectory(net, x, initial, "a", policy=head)[1]
    for j, key in enumerate(POLICIES):
        z, a, q = roll(
            net, head, x, initial, "a", key, [mask, pred][j] if j < 2 else None
        )
        assert (a.sum(-1) == 14).all()
        row = metrics(z, a, x.view(34, 56, 2, 112).mean(2), mask)
        values[key] = dict(
            **row, **q, **{"delta_" + k: 0.0 for k in ("mae", "crps", "temporal")}
        )
        if key == "cycle":
            assert row["blind16"] == 0
        if key == "quota7":
            hidden = torch.where(a[:, None], x, float("nan"))
            assert torch.equal(a, roll(net, head, hidden, initial, "a", key)[1])
    states = {4: base, 8: trajectory(net, x, initial, "a", forced=mask, k=8)[0]}
    result = swap(net, head, x, states, mask, "a", 12)
    assert len(result) == 10 and all(
        r["oracle"] <= r["reference"] + 1e-6 for r in result
    )
    lock = dict(cases=["a"])
    atomic_json(tmp_path / "model_run.json", lock)
    atomic_json(
        tmp_path / "cases/a.json",
        dict(
            case="a",
            lock=digest(lock),
            metrics=values,
            frames=len(x),
            swaps=result,
            seconds=1.0,
        ),
    )
    main(tmp_path, "policy")
    assert (tmp_path / "complete.json").is_file()
