"""A shared full CASL teacher with independently resumable, frame-balanced shards."""

import argparse
import heapq
import os
from pathlib import Path
import shutil
import time

import h5py
import numpy as np
import yaml

from .acceleration_cohort import FOLDS, lock_cohort
from .config import ROOT
from .delayed_casl import CONFIG
from .hybrid_casl import Official, replay
from .hybrid_contract import case_file, official_seed
from .preparation.casl import Adapter
from .preparation.common import atomic_json, digest, emit, read_json
from .provenance import sha256
from .speedbench import CoarseProfile, fingerprint
from .student_casl import (
    cold_archive,
    quality,
    reference_for,
    reuse_case,
    teacher_cold,
    teacher_video,
)
from .student_protocol import (
    CLIP_PROTOCOL,
    COLD_JOB,
    FULL_PROTOCOL,
    MID_PROTOCOL,
    archive_arrays,
    artifact,
    commit_array,
    committed,
    frames_for,
    role,
    verified_teacher,
)

SOURCE_JOB = 1932241
PILOT_CASES_PER_SHARD = 2


def allocate(cases, frames, count):
    weights = [(0, i) for i in range(count)]
    heapq.heapify(weights)
    groups = [[] for _ in range(count)]

    def weight(pair):
        return frames[pair[1]]["count"] * (2 if pair[0] == "test" else 1)

    for group, name in sorted(cases, key=lambda pair: (-weight(pair), pair[1])):
        load, i = heapq.heappop(weights)
        groups[i].append([group, name])
        heapq.heappush(weights, (load + weight((group, name)), i))
    return groups


def manifest_at(output):
    return read_json(output / "manifest.json")


def prepare(data, jobs, checkpoint, output, count, settings):
    old = verified_teacher(jobs / f"flow-student-v2-teacher-{SOURCE_JOB}")
    if old["protocol"] != CLIP_PROTOCOL or Path(old["data"]) != data.resolve():
        raise ValueError("The 512-case teacher source is incompatible")
    split = ROOT / "configs/splits/split.yaml"
    setup = ROOT / "configs/acceleration_core.yaml"
    population = lock_cohort(settings, split)
    original = lock_cohort(setup, split)
    if (
        old["cohort"] != original["identity"]
        or population["cases"]["train"][:512] != old["groups"]["train"]
    ):
        raise ValueError("The old 512 cases are not the ordered training prefix")
    train = population["cases"]["train"]
    test = population["cases"]["test"]
    mid = population["name"] == "student-1024-v1"
    develop = [] if mid else old["groups"]["develop"]
    expected = (1024, 0, 500) if mid else (6985, 32, 500)
    if (len(train), len(develop), len(test)) != expected:
        raise ValueError(
            "Expected full official train and test with locked development cases"
        )
    if len(set(train + develop + test)) != len(train + develop + test):
        raise ValueError("Train, validation and test overlap")
    weights = {
        f.relative_to(checkpoint).as_posix(): sha256(f)
        for f in checkpoint.rglob("*")
        if f.is_file()
    }
    if weights != old["official"] or (
        old["cold_steps"],
        old["warm_steps"],
        old["particles"],
        old["budget"],
    ) != (500, 50, 2, 14):
        raise ValueError("The full teacher weights or protocol differ")
    source = jobs / f"casl-flow-handoff-{COLD_JOB}"
    if sha256(source / "manifest.json") != old["cold_source_manifest"]:
        raise ValueError("Archived cold source changed")
    cfg = dict(old["clip_config"], seed=old["torch_seed"])
    options = yaml.safe_load(settings.read_text(encoding="utf-8"))
    files = {}
    groups = (
        dict(train=train, test=test)
        if mid
        else dict(train=train, develop=develop, test=test)
    )
    for group, names in groups.items():
        for name in names:
            path = data / FOLDS[role(group)] / name
            with h5py.File(path) as stream:
                n = stream["data/image"].shape[0]
            files[name] = dict(
                count=min(64, n) if group == "develop" else n, file=fingerprint(path)
            )
    reused = set(old["groups"]["train"] + develop)
    for name in reused:
        if files[name] != old["files"][name]:
            raise ValueError(f"Source data changed: {name}")
    cases = [(group, name) for group, names in groups.items() for name in names]
    shards = allocate([pair for pair in cases if pair[1] not in reused], files, count)
    for j, pair in enumerate(pair for pair in cases if pair[1] in reused):
        shards[j % count].append(list(pair))
    record = dict(
        protocol=MID_PROTOCOL if mid else FULL_PROTOCOL,
        cohort=population["identity"],
        data=str(data.resolve()),
        files=files,
        groups=groups,
        shards=shards,
        source_job=SOURCE_JOB,
        source_teacher=digest(old),
        reused=sorted(reused),
        cold_job=COLD_JOB,
        cold_source_manifest=old["cold_source_manifest"],
        learning_cases=old["learning_cases"],
        training_frames=sum(files[n]["count"] for n in train),
        clip_config=cfg,
        pool_cases=options["case_pool"],
        official=weights,
        seed=old["seed"],
        cold_steps=500,
        warm_steps=50,
        particles=2,
        budget=14,
    )
    file = output / "manifest.json"
    if file.is_file() and read_json(file) != record:
        raise ValueError("Full teacher identity changed at resume")
    atomic_json(file, record)
    training_bytes = sum(
        artifact(jobs / f"flow-student-v2-teacher-{SOURCE_JOB}", "teacher", "train", n)
        .stat()
        .st_size
        for n in old["groups"]["train"]
    )
    projected = (
        (record["training_frames"] - old["training_frames"])
        * training_bytes
        / old["training_frames"]
    )
    emit(
        "FULL_TEACHER_STORAGE",
        projected_new_train_gib=projected / 2**30,
        filesystem_free_gib=shutil.disk_usage(output).free / 2**30,
        note="Filesystem free is not the group quota; retained checkpoints/test receipts need extra space",
    )
    emit(
        "FULL_TEACHER_PLAN",
        rates="case frames weighted by number of sweeps",
        planned_frames=[
            sum(files[n]["count"] for _, n in shard if n not in reused)
            for shard in shards
        ],
        training_frames=record["training_frames"],
        reused=len(reused),
    )


def engines(checkpoint):
    official = Official(checkpoint)
    from zea.agent.selection import GreedyEntropy

    selector = GreedyEntropy(14, 112, 112, 112, entropy_sigma=1)
    entropy = official.jax.jit(
        lambda particles: official.jax.numpy.sum(
            selector.compute_pixelwise_entropy(particles), axis=1
        )
    )
    return official, entropy


def equivalence(engine, entropy, old, data, names):
    results = []
    for name in names:
        file = artifact(old, "teacher", "develop", name)
        if not committed(file):
            raise ValueError("Missing verified engineering probe input")
        ref = archive_arrays(file)
        frames = frames_for(data, "develop", name)[:12]
        new, _, _, _ = teacher_video(engine, frames, teacher_cold(ref), entropy, None)
        for key in ("mask", "next_action", "frame_index", "measurements"):
            np.testing.assert_array_equal(new[key], ref[key][: len(frames)])
        max_error = {}
        for key in ("posterior", "raw_scores"):
            expected = ref[key][: len(frames)]
            np.testing.assert_allclose(new[key], expected, atol=2e-4, rtol=2e-4)
            max_error[key] = float(abs(new[key] - expected).max())
        results.append(dict(case=name, frames=len(frames), max_error=max_error))
    return results


def fresh_case(engine, entropy, coarse, contract, source, output, data, group, name):
    dest = artifact(output, "teacher", group, name)
    count = contract["files"][name]["count"]
    if committed(dest):
        if (
            group != "test"
            or artifact(output, "references", group, name, ".json").is_file()
        ):
            return 0
    tick = time.perf_counter()
    path = data / FOLDS[role(group)] / name
    if fingerprint(path) != contract["files"][name]["file"]:
        raise ValueError("Physical input changed after locking the cohort")
    frames = frames_for(data, group, name)
    if len(frames) != count:
        raise ValueError("Frame count changed after locking the cohort")
    saved = case_file(source / "cold", role(group), name)
    if saved.is_file():
        cold, _ = cold_archive(source, group, name, frames, contract["seed"])
    else:
        cold = engine.cold(frames[0], official_seed(contract["seed"], name))
    arrays, prediction, warm, _ = teacher_video(engine, frames, cold, entropy, None)
    if group == "test":
        controls = dict(
            case=name,
            frames=count,
            lines=14,
            gpu=engine.jax.devices()[0].device_kind,
            native=dict(
                quality=quality(frames, prediction, arrays["mask"]),
                warm_action_s=warm[4:-1] or warm,
            ),
        )
        # Test truth and posteriors stay out of the supervised corpus.
        native_mask = arrays["mask"]
        arrays = {
            key: arr
            for key, arr in arrays.items()
            if key.startswith("cold_") or key == "seed"
        }
        arrays.update(
            mask=cold["mask"][None],
            measurements=cold["measurement"][:, cold["mask"], 0].T[None],
            posterior=cold["resume_posterior_samples"][..., -1][None],
            native_mask=native_mask,
        )
        if coarse is not None:
            masks, scores, action, replay_s = reference_for(
                coarse, engine, frames, cold
            )
            arrays["coarse4_mask"] = masks
            controls["coarse4"] = dict(
                quality=scores, warm_action_s=action, replay_s=replay_s
            )
    commit_start = time.perf_counter()
    commit_array(dest, arrays, case=name, count=count, elapsed_s=commit_start - tick)
    write_elapsed = time.perf_counter() - commit_start
    if group == "test":
        controls["teacher_case_sha"] = read_json(dest.with_suffix(".json"))["sha256"]
        atomic_json(artifact(output, "references", group, name, ".json"), controls)
    return dict(
        bytes=dest.stat().st_size,
        write_s=write_elapsed,
        elapsed_s=time.perf_counter() - tick,
        frames=count,
    )


def work(data, jobs, checkpoint, output, rank):
    contract = manifest_at(output)
    old = jobs / f"flow-student-v2-teacher-{SOURCE_JOB}"
    source = jobs / f"casl-flow-handoff-{COLD_JOB}"
    marker = output / "shards" / f"{rank}.json"
    if marker.exists():
        if read_json(marker)["manifest"] != digest(contract):
            raise ValueError("Shard manifest changed")
        return
    own = contract["shards"][rank]
    official, entropy = engines(checkpoint)
    gpu = official.jax.devices()[0].device_kind
    coarse = None
    if contract["protocol"] == FULL_PROTOCOL:
        coarse = Official.__new__(Official)
        coarse.adapter = Adapter(
            dict(CONFIG, checkpoint=str(checkpoint)),
            CoarseProfile("jax_coarse4", steps=4, dps=4).variant(),
        )
        coarse.jax = coarse.adapter.jax
    development = (
        contract["groups"].get("develop") or verified_teacher(old)["groups"]["develop"]
    )
    names = development[rank * 2 : rank * 2 + 2]
    probe = equivalence(official, entropy, old, data, names)
    emit("FULL_TEACHER_EQUIVALENCE", rank=rank, gpu=gpu, cases=probe)
    reused = set(contract["reused"])
    new = dict(bytes=0, write_s=0, elapsed_s=0, frames=0)
    pilot = []
    started = time.perf_counter()

    def run(group, name):
        receipt = artifact(output, "teacher", group, name, ".json")
        if name in reused:
            if not receipt.is_file() or (
                group == "develop"
                and not artifact(output, "references", group, name, ".json").is_file()
            ):
                reuse_case(old, output, group, name)
            return
        stats = fresh_case(
            official, entropy, coarse, contract, source, output, data, group, name
        )
        if stats:
            for key in new:
                new[key] += stats[key]
            if len(pilot) < PILOT_CASES_PER_SHARD:
                pilot.append(dict(case=name, **stats))
                if len(pilot) == PILOT_CASES_PER_SHARD:
                    emit(
                        "FULL_TEACHER_SHORT_RATE",
                        rank=rank,
                        frames_per_hour=new["frames"] * 3600 / new["elapsed_s"],
                        write_mib_s=new["bytes"] / 2**20 / new["write_s"],
                        cases=pilot,
                    )

    # Short real training probes count towards the final shard.
    seeds = [
        pair for pair in reversed(own) if pair[0] == "train" and pair[1] not in reused
    ][:2]
    for i, (group, name) in enumerate(
        seeds + [pair for pair in own if pair not in seeds], 1
    ):
        run(group, name)
        if i == 1 or i % 16 == 0 or i == len(own):
            emit("FULL_TEACHER_PROGRESS", rank=rank, done=i, total=len(own), **new)
    atomic_json(
        marker,
        dict(
            manifest=digest(contract),
            rank=rank,
            cases=len(own),
            gpu=gpu,
            worker_seconds=time.perf_counter() - started,
            probe=probe,
            pilot=pilot,
            **new,
        ),
    )


def finish(output):
    lock = manifest_at(output)
    all_cases = {n: g for g, names in lock["groups"].items() for n in names}
    replicas = [pair for shard in lock["shards"] for pair in shard]
    if len(replicas) != len(all_cases) or {n: g for g, n in replicas} != all_cases:
        raise ValueError("Teacher shards overlap or omit cases")
    records = []
    for i, shard in enumerate(lock["shards"]):
        row = read_json(output / "shards" / f"{i}.json")
        if (
            row["manifest"] != digest(lock)
            or row["rank"] != i
            or row["cases"] != len(shard)
        ):
            raise ValueError("Shard receipt changed")
        records.append(row)
    bytes_total = 0
    for name, group in all_cases.items():
        file = artifact(output, "teacher", group, name)
        marker = read_json(file.with_suffix(".json"))
        if marker["case"] != name or marker["count"] != lock["files"][name]["count"]:
            raise ValueError("Case completion receipt does not match locked plan")
        if (
            group != "train"
            and read_json(artifact(output, "references", group, name, ".json"))[
                "teacher_case_sha"
            ]
            != marker["sha256"]
        ):
            raise ValueError("Reference does not match locked case")
        bytes_total += file.stat().st_size
    records_seconds = max(r["worker_seconds"] for r in records)
    pilot_frames = sum(p["frames"] for r in records for p in r["pilot"])
    report = dict(
        identity=digest(lock),
        cases=len(all_cases),
        train_cases=len(lock["groups"]["train"]),
        training_frames=lock["training_frames"],
        reused_cases=len(lock["reused"]),
        bytes=bytes_total,
        new_frames=sum(r["frames"] for r in records),
        shard_wall_s=records_seconds,
        pilot_frames=pilot_frames,
        shards=records,
    )
    report["estimated_parallel_pilot_frames_per_hour"] = sum(
        3600
        * sum(x["frames"] for x in r["pilot"])
        / sum(x["elapsed_s"] for x in r["pilot"])
        for r in records
        if r["pilot"]
    )
    atomic_json(output / "complete.json", report)
    emit("FULL_TEACHER_COMPLETE", cases=len(all_cases), new_frames=report["new_frames"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=("prepare", "work", "finish", "independent-cold", "independent-replay"),
    )
    for key in ("data", "jobs", "checkpoint", "output", "config", "teacher"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--count", type=int)
    p.add_argument("--rank", type=int)
    p.add_argument("--case")
    p.add_argument("--seed", type=int)
    p.add_argument("--fold", choices=("test", "validation"), default="test")
    a = p.parse_args()
    if a.stage == "prepare":
        prepare(a.data, a.jobs, a.checkpoint, a.output, a.count, a.config)
    elif a.stage == "work":
        work(a.data, a.jobs, a.checkpoint, a.output, a.rank)
    elif a.stage == "finish":
        finish(a.output)
    elif a.stage == "independent-cold":
        name = a.case
        if (
            not name
            or Path(name).name != name
            or not name.endswith(".hdf5")
            or a.seed is None
        ):
            p.error(
                "independent-cold requires the physical case filename and protocol seed"
            )
        frames = frames_for(a.data, a.fold, name)
        cold = Official(a.checkpoint).cold(frames[0], official_seed(a.seed, name))
        from .preparation.common import atomic_npz

        atomic_npz(a.output, **cold, case=np.asarray(name), fold=np.asarray(a.fold))
    else:
        cold = archive_arrays(a.output / "independent-cold.npz")
        stream = archive_arrays(a.output / "independent-acquired.npz")
        name = str(cold["case"])
        fold = str(cold.get("fold", "test"))
        frames = frames_for(a.data, fold, name)
        masks = stream["mask"]
        if not np.array_equal(
            stream["measurement"], np.where(masks[:, None, :, None], frames, 0)
        ):
            raise ValueError("Independent stream changed true physical observations")
        prediction, _, seconds = replay(
            Official(a.checkpoint), cold, masks, stream["measurement"]
        )
        atomic_json(
            a.output / "independent.json",
            dict(
                case=name,
                fold=fold,
                frames=len(frames),
                expected_lines=14,
                weight=str(stream["weight"]),
                quality=quality(frames, prediction, masks),
                cold_s=float(cold["seconds"]),
                stream_s=float(stream["stream_s"]),
                replay_s=seconds,
            ),
        )


if __name__ == "__main__":
    main()
