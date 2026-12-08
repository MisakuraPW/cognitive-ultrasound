import numpy as np
import pytest
import torch

from cognitive_ultrasound.preparation.common import atomic_json, read_json
from cognitive_ultrasound.provenance import sha256
from cognitive_ultrasound.fast_belief.runner import load
from cognitive_ultrasound.student_casl import stage_clip_shard
from cognitive_ultrasound.student_clips import (
    ClipCorpus,
    clip_loss,
    decide,
    stop_decision,
    train_round,
    training_noise,
    update_model,
)
from cognitive_ultrasound.student_flow import (
    CHART,
    StudentFlow,
    fp32_attention,
    latent_alignment_loss,
    to_tokens,
)
from cognitive_ultrasound.student_protocol import (
    artifact,
    commit_array,
    reusable_teacher,
    LEGACY_PROTOCOL,
)


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(2)
    torch.manual_seed(4071)


def teacher_arrays(seed, count):
    rng = np.random.default_rng(seed)
    mask = np.array([(np.arange(112) + t + seed) % 8 == 0 for t in range(count)])
    return dict(
        posterior=rng.uniform(-1, 0.8, (count, 2, 112, 112)).astype(np.float32),
        measurements=rng.uniform(-1, 1, (count, 14, 112)).astype(np.float32),
        raw_scores=rng.random((count, 112), dtype=np.float32),
        mask=mask,
        next_action=np.roll(mask, -1, axis=0),
        frame_index=np.arange(count),
    )


def setup_corpus(tmp_path, **options):
    names = ["a.hdf5", "b.hdf5", "c.hdf5", "d.hdf5"]
    config = dict(
        batch=4,
        microbatch=2,
        warmup=2,
        supervised=4,
        seed=4071,
        validation_interval=2,
        max_updates=6,
        learning_rate=3e-4,
    )
    config.update(options)
    corpus = ClipCorpus(
        tmp_path,
        dict(
            clip_config=config,
            groups=dict(train=names),
            files={n: dict(count=10 + i) for i, n in enumerate(names)},
        ),
    )
    data = {}
    for i, n in enumerate(names):
        count = corpus.count[n]
        data[n] = teacher_arrays(i, count)
        commit_array(artifact(tmp_path, "teacher", "train", n), data[n])
        stage_clip_shard(tmp_path, n, count)
    return corpus, data


def test_scattered_angles_random_plan_and_independent_noise(tmp_path):
    corpus, raw = setup_corpus(tmp_path)
    plan = corpus.plan(5)
    assert plan == corpus.plan(5)
    assert plan != corpus.plan(6)
    assert len({n for n, _ in plan}) == 4
    measured, mask, posterior, score = corpus.batch(plan, torch.device("cpu"))
    assert measured.shape == (7, 4, 112, 112)
    assert not measured.masked_select(~mask.unsqueeze(-2)).any()
    for b, (name, start) in enumerate(plan):
        assert start + corpus.length <= corpus.count[name]
        for t in range(corpus.length):
            i = start + t
            np.testing.assert_array_equal(
                measured[t, b].numpy()[:, raw[name]["mask"][i]].T,
                raw[name]["measurements"][i],
            )
            np.testing.assert_array_equal(
                posterior[t, b].numpy(), raw[name]["posterior"][i]
            )
            np.testing.assert_array_equal(
                score[t, b].numpy(), raw[name]["raw_scores"][i]
            )
    noise = training_noise(corpus.config, 5, torch.device("cpu"))
    torch.testing.assert_close(
        noise[1], training_noise(corpus.config, 5, torch.device("cpu"))[1]
    )
    assert not torch.equal(noise[1][:, 0], noise[1][:, 1])


@pytest.mark.parametrize(
    "candidate", ("a-small", "a-large", "b-small", "b-large", "c-small", "c-large")
)
def test_real_batched_update_all_architectures(candidate, tmp_path):
    corpus, _ = setup_corpus(tmp_path, batch=2, microbatch=2)
    model = StudentFlow(candidate, stable=True)
    trainer = torch.optim.AdamW(model.parameters())
    before = next(model.parameters()).detach().clone()
    loss = update_model(model, trainer, corpus, 0, torch.device("cpu"))
    assert np.isfinite(loss).all()
    assert not torch.equal(before, next(model.parameters()).detach())


def test_no_teacher_assimilation_after_initialization(tmp_path, monkeypatch):
    corpus, _ = setup_corpus(tmp_path, batch=2, microbatch=2)
    model = StudentFlow("b-small", stable=True)
    data = corpus.batch(corpus.plan(0), torch.device("cpu"))
    noise = training_noise(corpus.config, 0, torch.device("cpu"))
    base_advance = model.advance
    states = []

    def observe(*args):
        result = base_advance(*args)
        states.append(result.detach().clone())
        return result

    monkeypatch.setattr(model, "advance", observe)
    with fp32_attention(True):
        first = clip_loss(model, data, noise, warmup=2)
        expected = states.copy()
        states.clear()
        targets = data[2].clone()
        targets[1:] += 1.0
        changed = clip_loss(
            model, (data[0], data[1], targets, data[3]), noise, warmup=2
        )
    assert not torch.equal(first, changed)
    for x, y in zip(expected, states, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_legacy_recurrent_attention_reaches_nonfinite_norm_and_bounded_variant_survives():
    device = torch.device("cpu")
    state_range = []
    for stable in (False, True):
        torch.manual_seed(4071)
        model = StudentFlow("c-small", stable=stable)
        rng = torch.Generator().manual_seed(912)
        pair = torch.rand((1, 2, 112, 112), generator=rng) * 0.8
        tested = torch.arange(112)[None] % 8 == 0
        init = torch.randn((1, 2, *CHART), generator=rng)
        state = model.initialize(pair, tested, pair[:, 0], init)
        with fp32_attention(True):
            for _ in range(112):
                eps = to_tokens(
                    torch.randn((1, 4, *CHART), generator=rng), model.layout
                )
                with torch.no_grad():
                    state = model.advance(state, pair[:, 0], tested, eps, 2)
            state_range.append(float(state.abs().max()))
            loss, _ = latent_alignment_loss(
                model,
                state,
                pair[:, 0],
                tested,
                pair,
                torch.ones((1, 112)),
                torch.tensor([0.65]),
                eps,
            )
            loss.backward()
            if not stable:
                with pytest.raises(RuntimeError, match="non-finite"):
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=True
                    )
            else:
                assert torch.isfinite(loss)
                assert torch.isfinite(
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=True
                    )
                )
    assert state_range[0] > 1e10 and state_range[1] < 6


def test_resume_next_clip_plan_and_optimizer_match(tmp_path, monkeypatch):
    corpus, _ = setup_corpus(tmp_path / "teacher", batch=2, microbatch=2, supervised=2)
    device = torch.device("cpu")
    stamp = {"same": "fixture"}
    normal = tmp_path / "normal"
    resumed = tmp_path / "resumed"
    normal.mkdir()
    resumed.mkdir()
    original = StudentFlow("a-small", stable=True)
    initial = {k: v.clone() for k, v in original.state_dict().items()}
    train_round(original, corpus, normal, device, 1, stamp)

    import cognitive_ultrasound.student_clips as clips

    monkeypatch.setattr(clips, "CHECKPOINT_INTERVAL", 1)
    real_update = clips.update_model

    def interrupt(model, optimizer, source, update, device):
        if update == 1:
            raise InterruptedError
        return real_update(model, optimizer, source, update, device)

    attempt = StudentFlow("a-small", stable=True)
    attempt.load_state_dict(initial)
    monkeypatch.setattr(clips, "update_model", interrupt)
    with pytest.raises(InterruptedError):
        train_round(attempt, corpus, resumed, device, 1, stamp)
    assert load(resumed / "last.pt")["state"]["updates"] == 1
    monkeypatch.setattr(clips, "update_model", real_update)
    reboot = StudentFlow("a-small", stable=True)
    reboot.load_state_dict(initial)
    train_round(reboot, corpus, resumed, device, 1, stamp)
    assert read_json(resumed / "round_training/1.json")["next_plan_update"] == 2
    for p, q in zip(original.parameters(), reboot.parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=0, atol=0)


def test_early_stop_restores_highest_psnr_even_below_patience_improvement():
    cfg = dict(
        max_updates=12000,
        minimum_validations=5,
        patience=4,
        min_psnr_improvement_db=0.02,
    )
    history = [
        dict(stage=i, updates=i * 1000, quality=dict(all=dict(psnr=x)))
        for i, x in enumerate([26, 26.007, 26.011, 26.009, 26.015], 1)
    ]
    assert stop_decision(history[:-1], cfg) == (3, 3, None)
    assert stop_decision(history, cfg) == (5, 4, "patience")


def test_validation_persists_decision_and_best_weights(tmp_path):
    names = [f"{i}.hdf5" for i in range(16)]
    contract = dict(
        learning_cases=names,
        clip_config=dict(
            max_updates=300,
            minimum_validations=2,
            patience=1,
            min_psnr_improvement_db=0.02,
        ),
    )
    for stage, score in [(1, 26), (2, 25.9)]:
        checkpoint = tmp_path / f"checkpoint-round-{stage}.pt"
        checkpoint.write_bytes(f"stage-{stage}".encode())
        receipt = sha256(checkpoint)
        atomic_json(
            tmp_path / "round_training" / f"{stage}.json",
            dict(stage=stage, updates=stage * 100, checkpoint_sha256=receipt),
        )
        atomic_json(tmp_path / "round_acquisition" / f"{stage}.json", dict(seconds=0.3))
        section = f"round-{stage}-2nfe"
        for name in names:
            quality = {
                k: dict(psnr=score, ssim=0.8, unobserved_mae=0.06)
                for k in ("all", "early", "middle", "late")
            }
            atomic_json(
                artifact(tmp_path, "replay", section, name, ".json"),
                dict(
                    case=name,
                    lines=14,
                    actual_lines=[14] * 64,
                    quality=quality,
                    acquired_sha="same",
                ),
            )
            atomic_json(
                artifact(tmp_path, "acquired", section, name, ".json"),
                dict(checkpoint=receipt, sha256="same"),
            )
        decide(tmp_path, contract, stage, validation_seconds=2.5)
        if stage == 1:
            assert not (tmp_path / "selected.pt").exists()
    selection = read_json(tmp_path / "selected.json")
    assert selection["stop"] == "patience" and selection["milestone"] == 1
    assert (tmp_path / "selected.pt").read_bytes() == b"stage-1"
    assert read_json(tmp_path / "training.json")["validation_seconds"] == 5.6


def test_teacher_expansion_rejects_changed_old_receipt():
    previous = {
        key: 1
        for key in (
            "cohort",
            "data",
            "official",
            "seed",
            "cold_steps",
            "warm_steps",
            "particles",
            "budget",
            "cold_job",
            "cold_source_manifest",
        )
    }
    previous.update(
        protocol=LEGACY_PROTOCOL,
        groups=dict(train=list(range(256)), develop=[512], confirm=[513]),
        files={i: {"count": 7} for i in [*range(256), 512, 513]},
    )
    new = dict(previous, groups=dict(previous["groups"], train=list(range(512))))
    reusable_teacher(new, previous)
    new["files"] = {**previous["files"], 0: {"count": 8}}
    with pytest.raises(ValueError, match="differ"):
        reusable_teacher(new, previous)
