from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cognitive_ultrasound import student_casl, student_full_teacher, student_full_val
from cognitive_ultrasound.preparation.common import read_json
from cognitive_ultrasound.student_protocol import MID_PROTOCOL, artifact, committed


def test_1024_schedule_and_validation_scope_are_independent():
    contract = dict(
        protocol=MID_PROTOCOL,
        groups=dict(train=list(range(1024))),
        clip_config=dict(batch=8, learning_rate=0.0003),
        pool_cases=128,
    )
    spec = student_full_val.validation_spec(contract)
    assert (spec["count"], spec["warm_steps"]) == (100, 4)
    cfg = student_full_val.schedule(contract)
    assert (cfg["updates_per_epoch"], cfg["max_updates"]) == (512, 20480)
    assert student_full_val.is_formal_round({"schedule": cfg}, 40)
    assert not student_full_val.is_formal_round({"schedule": cfg}, 41)


def test_validation_four_dps_and_official_test_fifty_are_separate(monkeypatch):
    class Engine:
        def __init__(self, checkpoint):
            self.mode = "50"

    def adapter(config, variant):
        return SimpleNamespace(jax="stub", variant=variant)

    monkeypatch.setattr(student_casl, "Official", Engine)
    monkeypatch.setattr(student_casl, "Adapter", adapter)
    short = student_casl.replay_engine(Path("weights"), 4)
    long = student_casl.replay_engine(Path("weights"), 50)
    assert (
        short.adapter.variant
        == student_casl.CoarseProfile("jax_coarse4", steps=4, dps=4).variant()
    )
    assert long.mode == "50"


def test_shared_native_test_case_is_resumable_and_cold_falls_back(
    tmp_path, monkeypatch
):
    name = "case.hdf5"
    frames = np.full((3, 112, 112, 1), 0.5, dtype=np.float32)
    mask = np.arange(112) % 8 == 0
    observed = np.where(mask[None, :, None], frames[0], 0)
    cold = dict(
        mask=mask,
        measurement=observed,
        resume_posterior_samples=np.zeros((2, 112, 112, 3), dtype=np.float32),
        seed=42,
    )
    calls = []

    def start(value, seed):
        calls.append(seed)
        return cold

    engine = SimpleNamespace(
        cold=start,
        jax=SimpleNamespace(devices=lambda: [SimpleNamespace(device_kind="stub")]),
    )
    monkeypatch.setattr(student_full_teacher, "frames_for", lambda *args: frames)
    monkeypatch.setattr(
        student_full_teacher, "fingerprint", lambda *args: {"source": 123}
    )

    def teacher_video(mod, frames, initial, *args):
        assert initial is cold
        return (
            {"mask": np.stack([mask] * 3), "cold_seed": 42, "seed": 42},
            frames * 0.8,
            [0.1, 0.1],
            [],
        )

    monkeypatch.setattr(student_full_teacher, "teacher_video", teacher_video)
    monkeypatch.setattr(
        student_full_teacher,
        "reference_for",
        lambda *args: (_ for _ in ()).throw(
            AssertionError("Unneeded duplicate test baseline")
        ),
    )
    contract = dict(files={name: dict(count=3, file={"source": 123})}, seed=42)
    args = (
        engine,
        None,
        None,
        contract,
        tmp_path / "no_archive",
        tmp_path / "output",
        tmp_path / "data",
        "test",
        name,
    )
    row = student_full_teacher.fresh_case(*args)
    assert row["frames"] == 3 and len(calls) == 1
    result = artifact(args[5], "teacher", "test", name)
    ref = read_json(artifact(args[5], "references", "test", name, ".json"))
    assert committed(result) and "native" in ref and "coarse4" not in ref
    assert student_full_teacher.fresh_case(*args) == 0 and len(calls) == 1
