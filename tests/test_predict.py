import numpy as np
import pytest
import torch
from cognitive_ultrasound.predict_core import (
    FutureFlow,
    crps_parts,
    trajectory,
    choose,
    greedy_prefix,
    integrate,
    cold,
    chart,
    packed,
    reveal,
    depth_chart,
    quality,
)
from cognitive_ultrasound.student_flow import StudentFlow
from cognitive_ultrasound.predict_run import fit, split, train_shard, WEIGHTS
from cognitive_ultrasound.predict_evaluate import evaluate, branches, exchange, numerics
from cognitive_ultrasound.student_protocol import committed, commit_array


@pytest.fixture
def data():
    torch.manual_seed(41)
    torch.set_num_threads(2)
    x = torch.randn(12, 112, 112)
    m = torch.arange(112)[None] % 8 == 0
    return (
        x,
        [torch.randn(1, 2, 112, 112), m, reveal(x[:1], m)],
        StudentFlow("a-small", stable=True).eval(),
        FutureFlow(8).eval(),
    )


def test_counts():
    assert all(len(v) == 64 for v in WEIGHTS.values())
    c = {"groups": dict(train=list(range(1024)), test=[20000])}
    v = dict(cases=list(range(2000, 2100)))
    assert list(map(len, split(c, v))) == [1024, 32, 68]
    v["cases"][4] = 1
    with pytest.raises(ValueError):
        split(c, v)


def test_crps():
    z = torch.randn(7, 8, 5, 9)
    y = torch.randn(7, 5, 9)
    a, b = crps_parts(z, y)
    bias = (z[:, :, None] - z[:, None, :]).abs().mean((1, 2)) / 2
    torch.testing.assert_close(a, (z - y[:, None]).abs().mean(1) - bias)
    torch.testing.assert_close(b, a - bias / 7)


def test_filter(data):
    x, start, m, head = data
    z, mask, _ = trajectory(m, x, start, "t", policy=head)
    from cognitive_ultrasound.student_train import acquire

    old = acquire(
        m,
        x.numpy()[..., None],
        dict(
            seed=41,
            mask=start[1].numpy(),
            posterior=start[0].numpy(),
            measurements=start[2][:, :, start[1][0]].transpose(1, 2).numpy(),
        ),
        "t",
        2,
        x.device,
    )
    assert np.array_equal(old["mask"], trajectory(m, x, start, "t")[1].numpy())
    assert mask.shape == (12, 112) and (mask.sum(1) == 14).all()
    hidden = torch.where(mask[:, None], x, float("nan"))
    a, b, _ = trajectory(m, hidden, start, "t", policy=head)
    torch.testing.assert_close(z, a)
    assert torch.equal(mask, b)
    x[5:] *= -3
    a, b, _ = trajectory(m, x, start, "t", policy=head)
    assert torch.equal(mask[:6], b[:6]) and torch.equal(z[:5], a[:5])
    assert not torch.equal(z[-1], a[-1])


def test_permutation_and_solver(data):
    x, initial, model, h = data
    z, mask, _ = trajectory(model, x, initial, "t")
    state = packed(model, z[:2])
    e = torch.randn_like(state)
    p = [2, 3, 0, 1]
    y = reveal(x[:2], mask[:2])
    q = integrate(model, state, y, mask[:2], e)
    torch.testing.assert_close(q, model.advance(state, y, mask[:2], e, 2))
    torch.testing.assert_close(
        q[:, p], integrate(model, state[:, p], y, mask[:2], e[:, p])
    )
    calls = []
    hook = model.velocity.register_forward_hook(lambda *a: calls.append(1))
    integrate(model, state, y, mask[:2], e, 4, "heun")
    assert len(calls) == 4
    hook.remove()
    with pytest.raises(ValueError):
        integrate(model, state, y, mask[:2], e, 1, "heun")
    with torch.no_grad():
        h.body[-1].weight.normal_()
    run = lambda a: h(
        z[:2, a], z[:2].mean(1), mask[:2], torch.ones(2), chart(model, e)[:, a]
    )
    torch.testing.assert_close(run(p), run(slice(None))[:, p], atol=2e-5, rtol=1e-4)


def test_branch(data):
    x, start, m, head = data
    z, mask, _ = trajectory(m, x, start, "t")
    with torch.no_grad():
        arms, held, ids, picks = exchange(m, head, z, mask, 5, "t")
        assert (
            (arms.sum(1) == 14).all()
            and arms.all(0).sum() == 13
            and not arms[:, held].any()
        )
        assert len(ids) == len(set(ids.tolist()))
        assert arms[picks["current"]].sum() == arms[picks["forecast"]].sum() == 14
        prior = z[4:5].clone()
        e = torch.randn_like(packed(m, prior))
        given = x[5:6].clone()
        a = branches(m, prior, arms[:3], given, e)
        given[:, :, held] = 99
        b = branches(m, prior, arms[:3], given, e)
        assert torch.equal(a, b) and torch.equal(prior, z[4:5])
        torch.testing.assert_close(
            a[1:2], branches(m, prior, arms[1:2], given, e), atol=1e-5, rtol=1e-4
        )


def test_fit_resume(data, tmp_path):
    x, initial, m, head = data
    examples = [tuple(v.numpy() for v in (x, *initial))] * 2
    a = train_shard(m, examples, ["A", "B"], x.device)
    assert np.all(a["t"] + a["h"] < len(x))
    z, mask, _ = trajectory(m, x, initial, "A")
    train = {k: torch.from_numpy(v) for k, v in a.items()}
    dev = [dict(z=z, m=mask, y=depth_chart(x))]
    best = fit(head, train, dev, tmp_path, x.device, epochs=1)
    again = fit(FutureFlow(8), train, dev, tmp_path, x.device, epochs=1)
    assert all(torch.equal(v, w) for v, w in zip(best.parameters(), again.parameters()))
    path = tmp_path / "file.npz"
    commit_array(path, a, case="A")
    assert committed(path)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        committed(path)


def test_eval(data):
    x, initial, m, head = data
    row, arrays = evaluate(
        dict(f0=m, f1=m, f2=m), lambda z, *args: z, x, initial, "test", False
    )
    assert row["metrics"]["common_base"] == row["metrics"]["common_future"]
    assert (arrays["f0"] == arrays["predict"]).all()
    assert row["metrics"]["h8_flow"]["mae"] > 0


def test_exchange_report(data, tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    from cognitive_ultrasound.predict_report import main
    from cognitive_ultrasound.preparation.common import atomic_json, digest, read_json
    from cognitive_ultrasound.provenance import sha256

    class Light(torch.nn.Module):
        def forward(self, current, history, observation, clock):
            return current * 0.1 + observation[..., : current.shape[-1]] * 0.25

    x, start, m, head = data
    m.velocity = Light()
    row, mat = evaluate(dict(f0=m, f1=m, f2=m), head, x, start, "t", True)
    assert mat["f0_count"].trace() == 0 and mat["f0_count"].sum() > 0
    lock = dict(evaluation=["t"], intervention=["t"])
    run = digest([lock, {}])
    file = tmp_path / "trace/t.npz"
    commit_array(file, mat, case="t")
    row.update(run=run, sha=sha256(file), wall_s=0.2)
    for key, value in [
        ("evaluation/t", row),
        ("model_run", lock),
        ("selected", {}),
        ("evaluated", dict(run=run, cases=1)),
        ("curve", []),
    ]:
        atomic_json(tmp_path / (key + ".json"), value)
    main(tmp_path)
    assert read_json(tmp_path / "complete.json")["sha256"] == sha256(
        tmp_path / "analysis.tar.gz"
    )
