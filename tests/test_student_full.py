from pathlib import Path

import numpy as np
import torch

from cognitive_ultrasound.student_full_cache import FullClipCorpus
from cognitive_ultrasound.student_full_teacher import allocate
from cognitive_ultrasound.student_protocol import (
    artifact,
    commit_array,
    frames_for,
    role,
)


def test_case_partition_is_deterministic_weighted_and_disjoint():
    cases = [("train", f"train{i}") for i in range(20)]
    cases += [("test", f"test{i}") for i in range(7)]
    frames = {name: {"count": 71 + (3 * i) % 47} for i, (_, name) in enumerate(cases)}
    shards = allocate(cases, frames, 4)
    assert allocate(list(reversed(cases)), frames, 4) == shards
    assert sorted(tuple(x) for shard in shards for x in shard) == sorted(cases)
    costs = [
        sum(frames[n]["count"] * (2 if g == "test" else 1) for g, n in shard)
        for shard in shards
    ]
    assert max(costs) - min(costs) <= max(2 * v["count"] for v in frames.values())


def fixture_names(count):
    names = [f"video-{i}.hdf5" for i in range(count)]
    return dict(
        clip_config=dict(seed=4071, batch=8, microbatch=2, warmup=2, supervised=4),
        pool_cases=16,
        groups=dict(train=names),
        files={n: dict(count=9) for n in names},
    )


def test_each_patient_visited_without_duplicate_inside_batch(tmp_path):
    lock = fixture_names(6985)
    lock["pool_cases"] = 128
    with FullClipCorpus(tmp_path, lock, byte_cap=0) as corpus:
        seen = set()
        for step in range(corpus.boundaries[-1]):
            plan = corpus.plan(step)
            assert len({n for n, _ in plan}) == 8
            assert all(0 <= start <= 2 for _, start in plan)
            seen.update(n for n, _ in plan)
        assert seen == set(lock["groups"]["train"])
        report = corpus.coverage(int(corpus.boundaries[-1]))
        assert report["unique_cases"] == 6985
        assert (
            sum(x["unique_supervised_frames"] for x in report["length_quartiles"])
            == report["unique_supervised_frames"]
        )
        assert report["unique_supervised_frames"] <= report["corpus_frames"]
        first = corpus.plan(871)
    with FullClipCorpus(tmp_path, lock, byte_cap=10000) as other:
        assert other.plan(871) == first


def test_prefetch_preserves_exact_batch_and_respects_ram_cap(tmp_path):
    lock = fixture_names(16)
    for i, n in enumerate(lock["groups"]["train"]):
        shape = 9
        mask = np.array([(np.arange(112) + i + j) % 8 == 0 for j in range(shape)])
        a = dict(
            mask=mask,
            posterior=np.full((shape, 2, 112, 112), i, dtype="f4"),
            measurements=np.full((shape, 14, 112), i + 1, dtype="f4"),
            raw_scores=np.full((shape, 112), i, dtype="f4"),
        )
        commit_array(artifact(tmp_path, "teacher", "train", n), a, case=n, count=shape)
    with FullClipCorpus(tmp_path, lock, byte_cap=0) as direct:
        baseline = direct.batch(direct.plan(0), torch.device("cpu"))
    with FullClipCorpus(tmp_path, lock, byte_cap=10 * 2**20) as prefetched:
        prefetched.prefetch(0)
        first = prefetched.batch(prefetched.plan(0), torch.device("cpu"))
        again = prefetched.batch(prefetched.plan(0), torch.device("cpu"))
        for a, b, c in zip(baseline, first, again, strict=True):
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(a, c)
        stats = prefetched.statistics()
        assert 0 < stats["peak_bytes"] <= stats["byte_cap"]
        assert stats["hits"] >= 8


def test_test_uses_physical_test_partition(monkeypatch):
    assert role("test") == "test"
    from cognitive_ultrasound import student_protocol

    monkeypatch.setattr(
        student_protocol, "truth", lambda data, g, n, cap: (data, g, n, cap)
    )
    assert frames_for(Path("x"), "test", "case.hdf5")[1] == "test"
    assert frames_for(Path("x"), "test", "case.hdf5")[-1] > 500
    assert frames_for(Path("x"), "develop", "case.hdf5")[-1] == 64
    assert frames_for(Path("x"), "validation", "case.hdf5")[1] == "development"
    assert frames_for(Path("x"), "validation", "case.hdf5")[-1] > 1002


def test_formal_validation_cannot_stop_from_the_old_small_cohort(tmp_path):
    import pytest
    from cognitive_ultrasound.preparation.common import atomic_json
    from cognitive_ultrasound.student_clips import decide, stop_decision
    from cognitive_ultrasound.student_full_val import POLICY, schedule

    cfg = formal_schedule(schedule)
    atomic_json(
        tmp_path / "round_training" / "1.json",
        {"updates": cfg["validation_interval"], "checkpoint_sha256": "unused"},
    )
    with pytest.raises(ValueError, match="500 complete"):
        decide(
            tmp_path, dict(full_validation=POLICY, learning_cases=list(range(16))), 1, 0
        )
    rows = [
        dict(
            stage=i,
            updates=i * cfg["validation_interval"],
            quality=dict(all=dict(psnr=v)),
        )
        for i, v in enumerate([26, 26.008, 26.019], 1)
    ]
    assert stop_decision(rows[:2], cfg) == (2, 1, None)
    assert stop_decision(rows, cfg) == (3, 2, "patience")


def test_locked_weight_is_highest_full_validation_psnr(tmp_path):
    import pytest
    from cognitive_ultrasound.preparation.common import atomic_json, digest
    from cognitive_ultrasound.provenance import sha256
    from cognitive_ultrasound.student_full_val import POLICY, schedule, verify_selection

    cfg = formal_schedule(schedule)
    lock = {"frames": 84953, "schedule": cfg}
    point = tmp_path / "selected.pt"
    point.write_bytes(b"best weight")
    info = sha256(point)
    values = [26, 26.02, 25.9]
    curve = [
        dict(
            stage=k,
            updates=k * cfg["validation_interval"],
            quality=dict(all=dict(psnr=v)),
            cases=500,
            validation_frames=84953,
            validation_identity=digest(lock),
            checkpoint_sha256=info if k == 2 else "other",
        )
        for k, v in enumerate(values, 1)
    ]
    file = tmp_path / "selected.json"
    record = dict(
        validation_policy=POLICY, milestone=2, curve=curve, checkpoint_sha256=info
    )
    atomic_json(file, record)
    _, best = verify_selection(tmp_path, lock)
    assert best["updates"] == 6992
    curve[1]["validation_frames"] = 500 * 64
    atomic_json(file, record)
    with pytest.raises(ValueError, match="qualifying full-validation"):
        verify_selection(tmp_path, lock)


def formal_schedule(schedule):
    lock = dict(
        groups=dict(train=list(range(6985))), clip_config=dict(batch=8), pool_cases=128
    )
    cfg = schedule(
        lock,
        dict(
            validation_every_epochs=1,
            max_epochs=4,
            snapshots_per_epoch=4,
            minimum_validations=3,
            patience=2,
            min_psnr_improvement_db=0.02,
        ),
    )
    assert cfg["updates_per_epoch"] == 3496 and cfg["snapshot_interval"] == 874
    return cfg


def test_allocation_projection_is_separate_from_scientific_schedule():
    from cognitive_ultrasound.student_clips import allocation_estimate

    cfg = dict(max_updates=4 * 3496, validation_interval=3496)
    history = [
        dict(
            seconds=1800,
            updates=3496,
            validation_seconds=14000,
            committed_replay_s=13500,
            validation_frames=84953,
        )
    ]
    result = allocation_estimate(history, cfg, 88167, now_s=1000, end_s=39_000)
    assert result["remaining_validation_rounds"] == 3
    assert result["additional_complete_rounds_estimate"] == 2
    assert result["projected_two_mode_test_replay_s"] > 26000


def test_weight_snapshot_can_fall_between_resume_intervals(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from cognitive_ultrasound import student_clips

    monkeypatch.setattr(student_clips, "update_model", lambda *args: [1.0] * 5)
    model = torch.nn.Linear(2, 2)
    c = SimpleNamespace(
        config=dict(
            validation_interval=3,
            max_updates=3,
            batch=1,
            supervised=1,
            warmup=0,
            snapshot_interval=2,
            learning_rate=0.001,
        )
    )
    student_clips.train_round(
        model, c, tmp_path, torch.device("cpu"), 1, {"test": True}
    )
    assert (tmp_path / "checkpoint-update-2.pt").is_file()
    assert (tmp_path / "checkpoint-round-1.pt").is_file()


def test_full_budget_and_plateau_recovery():
    from cognitive_ultrasound.student_clips import plateau_schedule
    from cognitive_ultrasound.student_full_val import schedule

    lock = dict(
        groups=dict(train=list(range(6985))),
        clip_config=dict(batch=8, learning_rate=3e-4),
        pool_cases=128,
    )
    cfg = dict(schedule(lock), learning_rate=3e-4)
    assert cfg["max_updates"] == 174800 and cfg["validation_interval"] == 3496

    def trajectory(values):
        rows = []
        lr = cfg["learning_rate"]
        for i, v in enumerate(values, 1):
            rows.append(
                dict(
                    stage=i,
                    updates=i * 3496,
                    learning_rate=lr,
                    quality=dict(all=dict(psnr=v)),
                )
            )
            _, decision, _ = plateau_schedule(rows, cfg)
            lr = decision["next_lr"]
        return rows

    stagnant = trajectory([26.0] * 14)
    assert plateau_schedule(stagnant[:13], cfg)[1]["stop"] is None
    best, decision, ledger = plateau_schedule(stagnant, cfg)
    assert best == 1 and decision["stop"] == "plateau_after_lr_recovery"
    assert [r["stage"] for r in ledger if r["lr"] != r["next_lr"]] == [4, 7, 10]
    assert ledger[10]["lr"] == cfg["min_learning_rate"]
    improving = trajectory([23 + i * 0.03 for i in range(50)])
    best, decision, _ = plateau_schedule(improving, cfg)
    assert best == 50 and decision["stop"] == "budget" and decision["reductions"] == 0


def test_plateau_rate_is_restored_in_optimizer_across_round_boundary(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    from cognitive_ultrasound import student_clips
    from cognitive_ultrasound.preparation.common import atomic_json

    rates = []

    def update(model, optimizer, *args):
        rates.append(optimizer.param_groups[0]["lr"])
        return [1.0] * 5

    monkeypatch.setattr(student_clips, "update_model", update)
    device = torch.device("cpu")
    cfg = dict(
        validation_interval=2,
        max_updates=4,
        batch=1,
        supervised=1,
        warmup=0,
        learning_rate=3e-4,
        lr_factor=0.5,
    )
    corpus = SimpleNamespace(config=cfg)
    stamp = {"test": True}
    student_clips.train_round(torch.nn.Linear(2, 2), corpus, tmp_path, device, 1, stamp)
    atomic_json(
        tmp_path / "validation" / "1.json",
        dict(lr_schedule=dict(stage=1, next_lr=0.00015, stop=None)),
    )
    student_clips.train_round(torch.nn.Linear(2, 2), corpus, tmp_path, device, 2, stamp)
    assert rates == [0.0003, 0.0003, 0.00015, 0.00015]


def test_validation_trace_round_trip_after_resume_without_measurement_copy(tmp_path):
    import pytest
    from cognitive_ultrasound.preparation.common import read_json
    from cognitive_ultrasound.student_protocol import (
        archive_arrays,
        compact_validation_trace,
        committed,
        restore_validation_trace,
    )

    rng = np.random.default_rng(51)
    frames = rng.normal(size=(77, 112, 112, 1)).astype("f4")
    masks = np.stack([(np.arange(112) + i) % 8 == 0 for i in range(len(frames))])
    observed = np.where(masks[:, None, :, None], frames, 0)
    source = {"size": 123, "identity": "frozen"}
    values = dict(mask=masks, measurement=observed)
    receipt = compact_validation_trace(values, source)
    path = tmp_path / "case.npz"
    commit_array(path, values, **receipt)
    assert committed(path)
    stored = archive_arrays(path)
    assert "measurement" not in stored and len(stored["frame_index"]) == 77
    receipt = read_json(path.with_suffix(".json"))
    recovered = restore_validation_trace(stored, receipt, frames, source)
    assert recovered.tobytes() == observed.tobytes()
    changed = frames.copy()
    changed[0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="bitwise"):
        restore_validation_trace(stored, receipt, changed, source)
    with pytest.raises(ValueError, match="identity"):
        restore_validation_trace(stored, receipt, frames, {"size": 124})
