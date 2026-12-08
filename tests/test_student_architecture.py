import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import pytest
import torch

from cognitive_ultrasound import (
    student_casl,
    student_protocol,
    student_report,
    student_train,
)
from cognitive_ultrasound.fast_belief.runner import load
from cognitive_ultrasound.preparation.common import atomic_json
from cognitive_ultrasound.provenance import sha256
from cognitive_ultrasound.student_flow import (
    CHART,
    StudentFlow,
    latent_alignment_loss,
    match_set,
    to_chart,
    to_tokens,
)


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.set_num_threads(2)
    torch.manual_seed(407)


def clip(seed=1):
    rng = np.random.default_rng(seed)
    n = 4
    frames = rng.random((n, 112, 112, 1), dtype=np.float32)
    mask = np.array([(np.arange(112) + i) % 8 == 0 for i in range(n)])
    targets = rng.random((n, 2, 112, 112), dtype=np.float32)
    arrays = dict(
        seed=seed,
        posterior=targets,
        raw_scores=rng.random((n, 112), dtype=np.float32),
        mask=mask,
        next_action=np.roll(mask, -1, axis=0),
        frame_index=np.arange(n),
        measurements=np.stack(
            [frame[:, m, 0].T for frame, m in zip(frames, mask, strict=True)]
        ),
        cold_seconds=np.array(0.7),
    )
    return frames, arrays


@pytest.mark.parametrize("candidate", student_protocol.CANDIDATES)
def test_all_six_learn_and_act_causally(candidate):
    frames, arrays = clip()
    model = StudentFlow(candidate)
    n = model.counts()
    assert n["velocity"] + n["score_readout"] == n["total"]
    limits = (
        (1_000_000, 3_000_000)
        if candidate.endswith("small")
        else (5_000_000, 10_000_000)
    )
    assert limits[0] <= n["total"] <= limits[1]
    chart = torch.randn(1, 4, *CHART)
    torch.testing.assert_close(
        to_chart(to_tokens(chart, model.layout), model.layout), chart
    )
    dev = torch.device("cpu")
    history = student_train.initial(
        model, arrays, dev, torch.Generator().manual_seed(42)
    )
    y, mask = student_train.case_inputs(arrays, 1, dev)
    pair = torch.from_numpy(arrays["posterior"][1:2])
    score = torch.from_numpy(arrays["raw_scores"][1:2])
    noise = to_tokens(chart, model.layout)
    loss, terms = latent_alignment_loss(
        model, history, y, mask, pair, score, torch.tensor([0.6]), noise
    )
    loss.backward()
    assert len(terms) == 4 and all(
        param.grad is not None and torch.isfinite(param.grad).all()
        for param in model.parameters()
    )
    model.eval()
    for steps in (1, 2):
        output = student_train.acquire(model, frames, arrays, "probe", steps, dev)
        mask = output["mask"][:, None, :, None]
        assert output["mask"].sum(1).tolist() == [14] * len(frames)
        np.testing.assert_array_equal(output["measurement"], np.where(mask, frames, 0))
        changed = np.where(mask, frames, -frames)
        unrelated = {**arrays, "posterior": arrays["posterior"].copy()}
        unrelated["posterior"][1:] = 90
        same = student_train.acquire(model, changed, unrelated, "probe", steps, dev)
        np.testing.assert_array_equal(same["mask"], output["mask"])


def test_particle_assignment_ignores_teacher_number():
    particles = torch.randn(2, 4, 5, 7)
    teacher = torch.randn(2, 2, 5, 7)
    torch.testing.assert_close(
        match_set(particles, teacher), match_set(particles, teacher.flip(1))
    )


def test_cache_contract_and_cold_selective_read(tmp_path):
    _, arrays = clip()
    student_protocol.validate_arrays(arrays, 4)
    with pytest.raises(ValueError, match="observation"):
        student_protocol.validate_arrays({**arrays, "next_action": arrays["mask"]}, 4)
    file = tmp_path / "case.npz"
    student_protocol.commit_array(file, arrays)
    assert student_protocol.committed(file)
    assert student_casl.saved_cold(file).keys() == {"seconds"}
    with file.open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="hash"):
        student_protocol.committed(file)


def test_interrupted_real_training_matches_continuous(tmp_path, monkeypatch):
    uninterrupted = tmp_path / "uninterrupted"
    resumed = tmp_path / "resumed"
    data = {"alpha": clip(1)[1], "beta": clip(2)[1]}
    contract = dict(groups=dict(train=list(data)), training_frames=8)
    device = torch.device("cpu")
    model = StudentFlow("a-small")
    start = {key: value.clone() for key, value in model.state_dict().items()}
    monkeypatch.setattr(student_train, "read_case", lambda *args: data[args[-1]])
    continuous = student_train.training_run(
        model, "a-small", tmp_path, tmp_path, uninterrupted, contract, device
    )
    final = {key: value.clone() for key, value in model.state_dict().items()}
    count = 0

    def interrupted(*args):
        nonlocal count
        count += 1
        if count == 2:
            raise InterruptedError
        return data[args[-1]]

    model.load_state_dict(start)
    monkeypatch.setattr(student_train, "read_case", interrupted)
    with pytest.raises(InterruptedError):
        student_train.training_run(
            model, "a-small", tmp_path, tmp_path, resumed, contract, device
        )
    assert load(resumed / "last.pt")["state"]["cases"] == 1
    monkeypatch.setattr(student_train, "read_case", lambda *args: data[args[-1]])
    restarted = StudentFlow("a-small")
    resumed_result = student_train.training_run(
        restarted, "a-small", tmp_path, tmp_path, resumed, contract, device
    )
    assert resumed_result["frames"] == continuous["frames"] == 6
    assert resumed_result["updates"] == continuous["updates"] == 2
    for key, value in restarted.state_dict().items():
        torch.testing.assert_close(value, final[key], rtol=0, atol=0)


def test_development_archive_and_pairing(tmp_path, monkeypatch):
    teacher = tmp_path / "teacher"
    out = tmp_path / "out"
    out.mkdir()
    case = "case.hdf5"
    lock = {"groups": {"develop": [case]}}
    monkeypatch.setattr(student_report, "verified_teacher", lambda path: lock)
    atomic_json(out / "model_run.json", dict(gpu="device"))
    atomic_json(out / "selected.json", dict(curve=[], milestone=100))
    atomic_json(out / "training.json", dict(updates=2))
    weight = out / "selected.pt"
    weight.write_bytes(b"frozen")
    frames, arrays = clip()
    quality = student_casl.quality(frames, frames * 0.8, arrays["mask"])
    base = student_casl.quality(frames, frames * 0.9, arrays["mask"])
    baseline = dict(quality=base, warm_action_s=[0.08, 0.09])
    for steps in (1, 2):
        section = f"selected-{steps}nfe"
        atomic_json(
            student_protocol.artifact(out, "replay", section, case, ".json"),
            dict(
                case=case,
                frames=4,
                lines=14,
                actual_lines=[14] * 4,
                quality=quality,
                warm_action_s=[0.02, 0.03],
                cold_s=0.7,
                bridge_s=0.1,
                replay_s=1,
                stream_s=0.2,
                student_peak_cuda_bytes=40,
                references=dict(native=baseline, coarse4=baseline, gpu="other device"),
            ),
        )
        atomic_json(
            student_protocol.artifact(out, "acquired", section, case, ".json"),
            dict(
                checkpoint=sha256(weight),
                steps=steps,
                gpu="device",
            ),
        )
    student_report.summarize(teacher, out, "b-small", "develop")
    result = json.loads((out / "development.json").read_text())
    pair = result["modes"]["2"]["references"]["native"]
    assert pair["paired_delta"]["psnr"]["mean"] < 0
    assert not pair["same_gpu_model"]
    with tarfile.open(out / "analysis.tar.gz") as bundle:
        manifest = json.load(bundle.extractfile("SHA256.json"))
        assert (
            hashlib.sha256(bundle.extractfile("case_pairs.csv").read()).hexdigest()
            == manifest["case_pairs.csv"]
        )


def test_shortlist_uses_two_nfe_quality_and_latency():
    rows = {}
    for index, name in enumerate(student_protocol.CANDIDATES):
        psnr = 25 - index * 0.11
        rows[name] = dict(
            gpu="same",
            modes={
                "2": dict(
                    quality={"all": dict(psnr=psnr, unobserved_mae=0.05)},
                    action=dict(p95_s=0.040 - index * 0.003),
                )
            },
        )
    selected = student_protocol.shortlist(rows)
    assert [row["candidate"] for row in selected] == ["b-large", "a-small"]
