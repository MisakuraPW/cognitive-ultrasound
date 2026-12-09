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
