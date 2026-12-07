import numpy as np
import torch

from cognitive_ultrasound.flow_attribution import (
    MODES,
    REFERENCE,
    case_path,
    regions,
    validation_choice,
    write_report,
)
from cognitive_ultrasound.flow_attribution_casl import branch_case, save_prepare
from cognitive_ultrasound.flow_attribution_torch import (
    DenseReadout,
    TemporalHandoff,
    dispersion,
    pixel_entropy,
    prefix_states,
    probe_case,
    score_for,
    structural_probe,
)
from cognitive_ultrasound.hybrid_bridge import Handoff
from cognitive_ultrasound.hybrid_contract import sample
from cognitive_ultrasound.preparation.common import atomic_json
from cognitive_ultrasound.provenance import sha256
from cognitive_ultrasound.sequence_drift import LocalDriftFlow


def fixture():
    torch.set_num_threads(2)
    torch.manual_seed(5)
    return LocalDriftFlow(8, 4, 8).requires_grad_(False).eval()


def test_dense_head_starts_exact_then_learns_separately():
    m = fixture()
    d = DenseReadout(m)
    state = torch.randn(2, 4, 3, 4, 28, 28)
    old = m.next_lines(state)[2]
    z = state[:, :, 2]
    torch.testing.assert_close(dispersion(d(z)), old)
    (d(z) + 0.5).square().mean().backward()
    assert d.angle.grad.abs().sum() > 0
    assert all(p.grad is None for p in m.parameters())
    for label in (
        "flow_future",
        "flow_current",
        "variance_first",
        "learned112",
        "decoded_entropy",
    ):
        scores = score_for(m, d, state, label)
        assert scores.shape == (2, 112)
        assert torch.isfinite(scores).all()


def test_temporal_handoff_keeps_current_and_noise_identical():
    m = fixture()
    bridge = Handoff().requires_grad_(False)
    temporal = TemporalHandoff()
    z = torch.randn(2, 2, 4, 28, 28)
    context = torch.randn(2, 4, 28, 28)
    past = torch.randn(2, 2, 4, 28, 28)
    short, long = prefix_states(
        bridge, temporal, z, context, past, torch.Generator().manual_seed(55)
    )
    torch.testing.assert_close(short[:, :, 1:], long[:, :, 1:])
    assert not short[:, :, 0].any()
    torch.testing.assert_close(long[:, :, 0], past[:, 1, None].expand_as(long[:, :, 0]))
    m.forecast_lines(long[:, :, 2].flatten(0, 1)).square().mean().backward()
    assert temporal.update[-1].weight.grad.abs().sum() > 0


def test_branch_shares_rng_and_evaluates_only_own_observations():
    rng = np.random.default_rng(9)
    frames = rng.uniform(-1, 1, (6, 112, 112, 1)).astype(np.float32)
    indices = np.array([1, 3])
    actions = np.zeros((2, len(MODES), 112), dtype=bool)
    for k in range(len(MODES)):
        actions[:, k, k : k + 14] = True
    history = dict(
        indices=indices, snap_resume_seed=np.array([[0, 33], [0, 67]], dtype=np.int32)
    )

    class Sampler:
        def __init__(self):
            self.adapter = self
            self.seeds = []

        def restore(self, value):
            self.seeds.append(value["resume_seed"].tolist())

        def step(self, measurement, mask, *, force):
            assert force and not measurement[:, ~mask].any()
            return measurement, None, None, 1.0

    sampler = Sampler()
    out = branch_case(sampler, frames, history, dict(indices=indices, actions=actions))
    assert sampler.seeds == [[0, 33]] * len(MODES) + [[0, 67]] * len(MODES)
    assert [r["frame"] for r in out["rows"]["rotate"]] == [2, 4]
    assert all(v == 0 for v in out["common_unobserved_delta"].values())
    assert not regions(actions[0, 0])[1, 111]


def test_entropy_and_synthetic_subgrid_bias():
    fixture()
    raw = torch.zeros(1, 2, 1, 112, 112)
    raw[:, 1, :, :, 12] = 1
    scores = pixel_entropy(raw)
    assert scores[0, 12] > 0 and scores[0, 0] == 0
    bias = structural_probe(torch.device("cpu"))
    assert 0.46 < bias["iid112"] < 0.54
    assert bias["interpolated_particles"] > bias["variance_first"] > bias["iid112"]


def test_resume_rebuilds_uncommitted_npz_and_selection_uses_dev(tmp_path):
    dst = case_path(tmp_path, "common", "develop", "case.hdf5")
    dst.parent.mkdir(parents=True)
    np.savez(dst, mask=np.zeros((1, 112)))
    save_prepare(tmp_path, "develop", "case.hdf5", lambda: dict(mask=np.ones((2, 112))))
    with np.load(dst) as data:
        assert len(data["mask"]) == 2
    save_prepare(
        tmp_path,
        "develop",
        "case.hdf5",
        lambda: (_ for _ in ()).throw(AssertionError()),
    )
    quality = {key: dict(psnr=1) for key in MODES}
    quality["variance_first"]["psnr"] = 2
    atomic_json(
        case_path(tmp_path, "branches", "develop", "case.hdf5", ".json"),
        dict(quality=quality),
    )
    assert validation_choice(tmp_path, ["case.hdf5"]) == "variance_first"


def test_real_torch_case_and_report_pipeline(tmp_path, monkeypatch):
    from cognitive_ultrasound import flow_attribution

    monkeypatch.setattr(flow_attribution, "historical_diagnostics", lambda *_: {})
    model = fixture()
    model.set_correction("residual")
    bridge = Handoff()
    dense = DenseReadout(model)
    frames = (
        np.random.default_rng(11).uniform(-1, 1, (6, 112, 112, 1)).astype(np.float32)
    )
    initial = np.zeros(112, dtype=bool)
    initial[::8] = True
    masks = np.stack([np.roll(initial, i) for i in range(len(frames))])
    observed = np.stack([sample(frame, mask) for frame, mask in zip(frames, masks)])
    particles = np.stack([frames[1, ..., 0], frames[2, ..., 0]], axis=0)
    samples = np.repeat(particles[None, ..., None], 3, axis=-1)
    cold = dict(
        valid=[False, False, True],
        mask=initial,
        measurement=observed[0],
        resume_posterior_samples=samples[0],
    )
    history = dict(
        mask=masks,
        measurement=observed,
        indices=np.array([1]),
        snap_resume_posterior_samples=samples,
        official_entropy=np.ones((1, 112), np.float32),
        native_next=masks[2:3],
        snap_resume_seed=np.array([[0, 55]]),
    )
    scores, rows = probe_case(
        model, bridge, dense, frames, history, cold, "confirm.hdf5", torch.device("cpu")
    )
    assert scores["actions"].shape == (1, len(MODES), 112)

    class Backend:
        def __init__(self):
            self.adapter = self

        def restore(self, value):
            assert value["resume_seed"][1] == 55

        def step(self, y, mask, *, force):
            return y, None, None, 1.0

    branch = branch_case(Backend(), frames, history, scores)
    out = tmp_path / "flow-attribution-1"
    historical = tmp_path / f"casl-flow-handoff-{REFERENCE}" / "summary.json"
    atomic_json(historical, {"archived": True})
    archive = tmp_path / "official" / "benchmark"
    atomic_json(archive.parent / "cohort.json", {"identity": "cohort"})
    groupnames = dict(develop=["develop.hdf5"], confirm=["confirm.hdf5"])
    atomic_json(
        out / "lock.json",
        dict(
            archive=str(archive),
            protocol=dict(groups=groupnames, cohort="cohort"),
            source={"summary.json": sha256(historical)},
        ),
    )
    for group, names in groupnames.items():
        name = names[0]
        atomic_json(
            case_path(out, "branches", group, name, ".json"), dict(case=name, **branch)
        )
        atomic_json(
            case_path(out, "latent", group, name, ".json"), dict(case=name, rows=rows)
        )
    validation_choice(out, groupnames["develop"])
    closed = {
        m: branch["quality"]["flow_future"]
        for m in (
            "one_frame",
            "selected",
            "third_only",
            "three_history",
            "native_second",
        )
    }
    atomic_json(
        case_path(out, "closed_density", "confirm", "confirm.hdf5", ".json"),
        dict(case="confirm.hdf5", quality=closed, from_fourth=closed),
    )
    dev = "develop.hdf5"
    atomic_json(
        case_path(out, "flow_time", "develop", dev, ".json"),
        dict(
            cold_s=1.0,
            handoff_wall_s=0.4,
            stream_wall_s=2.0,
            action_s={"flow": [0.15]},
            probe_s={"flow_4p_2nfe": [0.14]},
            probe_peak_bytes={"flow_4p_2nfe": 1024},
        ),
    )
    atomic_json(
        case_path(out, "official_time", "develop", dev, ".json"),
        {m: dict(warm_action_s=[0.1]) for m in ("official50", "coarse4")},
    )
    atomic_json(
        out / "profile.json", dict(stages={"velocity_1": dict(gpu_event_ms=10.0)})
    )
    atomic_json(out / "interpolation_probe.json", {"schema": 1})
    write_report(out)
    assert (out / "complete.json").is_file() and "流匹配选线速度" in (
        out / "report.md"
    ).read_text(encoding="utf-8")
