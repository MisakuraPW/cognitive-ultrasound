import copy

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cognitive_ultrasound.fast_belief.runner import checkpoint, restore
from cognitive_ultrasound.sequence_belief import SequenceFlow, align, choose, crps, fixed_lines, observed
from cognitive_ultrasound.sequence_belief_eval import evaluate_case
from cognitive_ultrasound.sequence_belief_run import codec_matches_training_cohort, summarize
from cognitive_ultrasound.sequence_belief_train import fit, train_batch


@pytest.fixture
def model():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    return SequenceFlow(codec_width=4, channels=4, width=8)


def test_alignment_and_ties(model):
    slots = torch.arange(3).reshape(1, 1, 3, 1, 1, 1)
    assert align(slots).flatten().tolist() == [1, 2, 2]
    tied = choose(torch.zeros(2, 112))
    assert tied[0].nonzero().flatten().tolist() == list(range(14))
    assert torch.equal(tied[0], tied[1])
    assert torch.count_nonzero(crps(torch.zeros(1, 4, 16, 112), torch.zeros(1, 16, 112))) == 0


@torch.no_grad()
def test_unobserved_perturbations_and_no_decode(model, monkeypatch):
    x = torch.randn(1, 1, 112, 112)
    lines = fixed_lines(1, x.device)
    y, mask = observed(x, lines)
    other, _ = observed(x + ~mask * 10, lines)
    torch.testing.assert_close(y, other, rtol=0, atol=0)
    noise = torch.randn(1, 4, 3, 4, 28, 28)
    monkeypatch.setattr(model.codec.decoder, "forward", lambda _: pytest.fail("action leaked into decoder"))
    result = []
    for measure in (y, other):
        source, context = model.conditioned(measure, mask, None, noise, True, False)
        assert torch.count_nonzero(source[:, :, 0]) == 0
        assert not torch.equal(source[:, 0], source[:, 1])
        state = model.integrate(source, context)
        assert torch.count_nonzero(state[:, :, 0]) == 0
        result.append(model.next_lines(state)[0])
    assert torch.equal(*result)


def test_future_causality_and_delayed_projection(model, tmp_path):
    video = torch.rand(4, 1, 112, 112) * 2 - 1
    sample = tmp_path / "evaluation" / "development_active_4nfe" / "case.npz"
    first = evaluate_case(model, video, 42, "active", ablate=True, sample=sample)
    modified = video.clone()
    modified[1:] *= -1
    other = evaluate_case(model, modified, 42, "active")
    assert first["rows"][0]["next_lines"] == other["rows"][0]["next_lines"]
    assert first["rows"][0]["now"] == other["rows"][0]["now"]
    assert "late" in first["rows"][0] and "late" not in first["rows"][-1]
    assert "late_without_new_evidence" in first["rows"][2]
    assert all(r["late"]["observed_max_error"] == 0 for r in first["rows"][:-1])
    assert first["projection_post_max"] == 0
    assert first["cold_action_s"] <= first["cold_display_s"]
    assert sample.with_suffix(".png").is_file()
    assert summarize([first])["delay"]["psnr"]["cases"] == 1


def test_update_codec_freeze_and_exact_resume(model):
    clip = torch.randn(1, 4, 1, 112, 112)
    flags = torch.tensor([True]), torch.tensor([False])
    codec = {k: v.clone() for k, v in model.codec.state_dict().items()}
    def make_optimizer(m):
        return torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-4)

    def step(m, opt, seed):
        r = train_batch(m, opt, clip, torch.Generator().manual_seed(seed), *flags, True, 1.)
        assert r["warm_history_frames"] == 2
        assert r["grad"] == r["grad"]

    optim = make_optimizer(model)
    step(model, optim, 12)
    saved = copy.deepcopy(checkpoint(model, optim, {"updates": 1}))
    step(model, optim, 13)
    resumed = SequenceFlow(codec_width=4, channels=4, width=8)
    resumed_opt = make_optimizer(resumed)
    assert restore(saved, resumed, resumed_opt)["updates"] == 1
    step(resumed, resumed_opt, 13)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, resumed.state_dict()[k], rtol=0, atol=0)
    for k, v in model.codec.state_dict().items():
        torch.testing.assert_close(v, codec[k], rtol=0, atol=0)


def test_tiny_hdf5_fit_selects_only_the_warm_checkpoint(model, tmp_path):
    for i, role in enumerate(("train", "val")):
        folder = tmp_path / role
        folder.mkdir()
        with h5py.File(folder / f"{i}.hdf5", "w") as handle:
            data = np.random.default_rng(i).uniform(-60, 0, size=(6, 112, 112))
            handle.create_dataset("data/image", data=data.astype("float32"))
    output = tmp_path / "results"
    output.mkdir()
    cfg = dict(seed=3, lr=2e-4, select_cases=1, preheat_epochs=1, frames=3, batch=1,
               epochs=2, checkpoint_every=1, grad_clip=1., validate_every=2, patience=5)
    cohort = dict(cases=dict(train=["0.hdf5"], development=["1.hdf5"]), frames=5)
    best = fit(model, tmp_path, cohort, output, "fixture", cfg, torch.device("cpu"))
    assert best.is_file() and (output / "preheat.pt").is_file()
    assert fit(model, tmp_path, cohort, output, "fixture", cfg, torch.device("cpu")) == best


def test_formal_codec_did_not_consume_shared_test():
    cohort = {"identity": "shared", "split_sha256": "split",
              "cases": {"train": ["a"], "development": ["b"], "test": ["c"]}}
    manifest = {"common_cohort": "shared", "split_sha256": "split",
                "cohorts": {"train": ["a"], "development": ["b"], "test": []}}
    assert codec_matches_training_cohort(manifest, cohort)
    manifest["cohorts"]["test"] = cohort["cases"]["test"]
    assert not codec_matches_training_cohort(manifest, cohort)
