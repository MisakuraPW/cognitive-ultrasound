import pytest
import torch

from cognitive_ultrasound.sequence_belief import fixed_lines, observed
from cognitive_ultrasound.sequence_belief_eval import evaluate_case
from cognitive_ultrasound.sequence_drift import LocalDriftFlow
from cognitive_ultrasound.sequence_drift_train import objective
from cognitive_ultrasound.sequence_transfer_run import candidate, select_start


@pytest.mark.parametrize("arm", ["residual", "adaptive"])
def test_drift_reads_only_acquired_lines_and_respects_cold_source(arm):
    torch.set_num_threads(2)
    model = LocalDriftFlow(8, 4, 8)
    model.set_correction(arm)
    images = torch.rand(1, 1, 112, 112)
    lines = fixed_lines(1, "cpu")
    measurement, mask = observed(images, lines)
    changed, _ = observed(torch.where(mask, images, images + 50), lines)
    history, noise = torch.randn(2, 1, 4, 3, 4, 28, 28)
    warm, condition = model.conditioned(measurement, mask, history, noise, False, True)
    again, same_condition = model.conditioned(changed, mask, history, noise, False, True)
    assert torch.equal(warm, again)
    assert all(torch.equal(a, b) for a, b in zip(condition, same_condition))
    cold, _ = model.conditioned(measurement, mask, None, noise, True, False)
    assert cold[:, :, 0].count_nonzero() == 0
    assert torch.equal(cold[:, :, 1:], noise[:, :, 1:])


def test_truncated_long_training_and_paired_state_probe():
    torch.set_num_threads(2)
    torch.manual_seed(123)
    model = LocalDriftFlow(8, 4, 8)
    model.set_correction("residual")
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.0001)
    frozen = {k: x.clone() for k, x in model.codec.state_dict().items()}
    clip = torch.rand(17, 1, 112, 112) * 2 - 1
    out = objective(model, clip, opt, torch.Generator().manual_seed(9), steps=2,
                    allow_reset=False, multi_step=True, active=True)
    assert out["prefix_frames"] == out["gradient_frames"] == 8
    assert out["grad_norm"] > 0
    assert model.residual_adapter.weight.abs().sum() > 0
    assert all(torch.equal(x, frozen[k]) for k, x in model.codec.state_dict().items())
    assert all(p.grad is None for p in model.codec.parameters())
    main = evaluate_case(model.eval(), clip[:4], 100, "fixed", steps=2)
    paired = evaluate_case(model, clip[:4], 100, "fixed", steps=2, paired_steps=4)
    assert main["now"] == paired["now"]
    assert [r["lines"] for r in main["rows"]] == [r["lines"] for r in paired["rows"]]
    assert paired["rows"][-1]["same_state_steps"]["steps"] == 4


def test_validation_selection_rejects_different_protocol_and_modified_weights(tmp_path):
    contract = dict(seed=42, lines=14, role="validation")
    records = []
    for model, score in (("local", .3), ("pretrained", .2), ("random", .4)):
        file = tmp_path / model
        file.write_text(model)
        records.append(candidate(model, file, score, contract))
    assert select_start(records, contract)["arm"] == "pretrained"
    with pytest.raises(ValueError, match="comparable"):
        select_start(records, {**contract, "lines": 7})
    (tmp_path / "local").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        select_start(records, contract)
