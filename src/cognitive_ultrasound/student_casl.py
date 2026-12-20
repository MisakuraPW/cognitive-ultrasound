"""Shared original teacher, strong acquisition controls, and frozen 50-step replay."""

import argparse
import os
from pathlib import Path
import time

import numpy as np

from .delayed_casl import CONFIG, project
from .flow_attribution_casl import from_history
from .hybrid_casl import Official, replay
from .hybrid_contract import case_file, official_seed, sample
from .preparation.casl import Adapter
from .preparation.common import atomic_json, digest, emit, read_json
from .provenance import sha256
from .speedbench import CoarseProfile, fingerprint, measurements
from .student_protocol import (
    ATTRIBUTION_JOB,
    CLIP_FIELDS,
    CLIP_PROTOCOL,
    LARGE_PROTOCOLS,
    MID_PROTOCOL,
    COLD_JOB,
    LEGACY_TEACHER,
    METRICS,
    MILESTONES,
    archive_arrays,
    artifact,
    commit_array,
    committed,
    frames_for,
    identity,
    role,
    reusable_teacher,
    restore_validation_trace,
    validate_arrays,
    verified_teacher,
)


def quality(frames, prediction, mask):
    rows = [
        measurements(f, p, np.broadcast_to(m[None, :, None], f.shape))
        for f, p, m in zip(frames, prediction, mask, strict=True)
    ]
    thirds = np.array_split(np.arange(len(rows)), 3)
    segments = {"all": rows}
    for name, indices in zip(("early", "middle", "late"), thirds, strict=True):
        segments[name] = [rows[i] for i in indices] or rows[-1:]
    return {
        phase: {key: float(np.mean([r[key] for r in values])) for key in METRICS}
        for phase, values in segments.items()
    }


def teacher_cold(arrays):
    return {key[5:]: arrays[key] for key in arrays.keys() if key.startswith("cold_")}


def saved_cold(path):
    with np.load(path, allow_pickle=False) as arrays:
        return teacher_cold(arrays)


def cold_archive(source, group, name, frames, seed):
    path = case_file(source / "cold", role(group), name)
    cold = archive_arrays(path)
    if (
        int(cold["seed"]) != official_seed(seed, name)
        or not np.array_equal(cold["valid"], [False, False, True])
        or not np.array_equal(sample(frames[0], cold["mask"]), cold["measurement"])
        or cold["resume_posterior_samples"].shape != (2, 112, 112, 3)
    ):
        raise ValueError(f"Cold archive does not match {name}")
    return cold, sha256(path)


def sparse_source(jobs, contract):
    source = jobs / f"flow-attribution-{ATTRIBUTION_JOB}"
    if not (source / "complete.json").is_file():
        return None
    lock = read_json(source / "lock.json")
    marker = read_json(source / "complete.json")
    if (
        digest(lock) != marker["lock"]
        or lock["official"] != contract["official"]
        or lock["official_seed"] != contract["seed"]
        or lock["protocol"]["cohort"] != contract["cohort"]
        or Path(lock["data"]).resolve() != Path(contract["data"]).resolve()
        or lock["source"]["manifest.json"] != contract["cold_source_manifest"]
    ):
        return None
    return source


def sparse_case(source, name):
    file = artifact(source, "common", "train", name)
    if not file.is_file():
        return None
    if not committed(file):
        raise ValueError("Sparse teacher input does not have a completed receipt")
    return archive_arrays(file)


def reuse_snapshot(engine, sparse, t, previous_masks, mask, measured):
    if sparse is None or t not in sparse["indices"]:
        return None
    from zea.func import split_seed

    i = int(np.flatnonzero(sparse["indices"] == t)[0])
    cached = from_history(sparse, i)
    state = engine.adapter.state
    expected_seed = split_seed(state.seed, 3)[-1]
    expected_buffer = np.concatenate(
        (np.asarray(state.measurement_buffer.buffer)[..., 1:], measured), axis=-1
    )
    if not (
        np.array_equal(sparse["mask"][:t], np.stack(previous_masks))
        and np.array_equal(sparse["mask"][t], mask)
        and np.array_equal(sparse["measurement"][t], measured)
        and np.array_equal(cached["resume_buffer"], expected_buffer)
        and np.array_equal(
            cached["resume_mask"][..., :-1], np.asarray(state.mask)[..., 1:]
        )
        and np.array_equal(cached["resume_seed"], np.asarray(expected_seed))
        and np.array_equal(
            cached["resume_selected_lines"].astype(bool), sparse["native_next"][i]
        )
    ):
        return None
    engine.adapter.restore(cached)
    posterior = np.asarray(cached["resume_posterior_samples"])[..., -1]
    raw = posterior[0, ..., None]
    return project(raw, measured, mask, official=True)


def teacher_video(engine, frames, cold, entropy, sparse):
    engine.adapter.restore(cold)
    particles = [cold["resume_posterior_samples"][..., -1]]
    masks, actions = [cold["mask"]], [cold["next_mask"]]
    lines = [cold["measurement"][:, cold["mask"], 0].T]
    predictions, times = [cold["prediction"]], []
    borrowed = [0]
    for t, frame in enumerate(frames[1:], 1):
        mask = actions[-1]
        y = sample(frame, mask)
        result = reuse_snapshot(engine, sparse, t, masks, mask, y)
        if result is None:
            result, action, elapsed, _ = engine.step(y, mask, collect_action=True)
            times.append(elapsed)
        else:
            borrowed.append(t)
            action = np.asarray(engine.adapter.state.selected_lines, dtype=bool)
        masks.append(mask)
        actions.append(action)
        lines.append(y[:, mask, 0].T)
        predictions.append(result)
        particles.append(np.asarray(engine.adapter.state.posterior_samples)[..., -1])
    particles = np.stack(particles).astype(np.float32, copy=False)
    raw = np.concatenate(
        [
            np.asarray(entropy(engine.jax.numpy.asarray(particles[i : i + 32])))
            for i in range(0, len(frames), 32)
        ]
    ).astype(np.float32, copy=False)
    arrays = dict(
        posterior=particles,
        raw_scores=raw,
        mask=np.stack(masks),
        next_action=np.stack(actions),
        measurements=np.stack(lines),
        frame_index=np.arange(len(frames), dtype=np.int32),
        seed=cold["seed"],
        **{f"cold_{k}": v for k, v in cold.items()},
    )
    validate_arrays(arrays, len(frames))
    return arrays, np.stack(predictions), times, borrowed


def reference_for(coarse, official, frames, cold):
    coarse.adapter.restore(cold)
    masks = [cold["mask"]]
    timing = []
    action = cold["next_mask"]
    for frame in frames[1:]:
        masks.append(action)
        _, action, elapsed, _ = coarse.step(
            sample(frame, action), action, collect_action=True
        )
        timing.append(elapsed)
    masks = np.stack(masks)
    observed = np.stack([sample(f, m) for f, m in zip(frames, masks, strict=True)])
    prediction, _, seconds = replay(official, cold, masks, observed)
    return (
        masks,
        quality(frames, prediction, masks),
        timing[4:-1] or timing,
        float(seconds),
    )


def reuse_case(source, destination, group, name):
    original = artifact(source, "teacher", group, name)
    current = artifact(destination, "teacher", group, name)
    if not committed(original):
        raise ValueError(f"Legacy teacher case missing: {name}")
    receipt = read_json(original.with_suffix(".json"))
    current.parent.mkdir(parents=True, exist_ok=True)
    if not current.exists():
        os.link(original, current)
    if not os.path.samefile(original, current):
        raise ValueError(f"Reused teacher file differs: {name}")
    atomic_json(current.with_suffix(".json"), receipt)
    if group != "train":
        report = read_json(artifact(source, "references", group, name, ".json"))
        if report["teacher_case_sha"] != receipt["sha256"]:
            raise ValueError(f"Legacy reference differs: {name}")
        atomic_json(artifact(destination, "references", group, name, ".json"), report)


def stage_clip_shard(output, name, count):
    """Pack frame-contiguous, mmap-readable teacher arrays once on SHARE."""
    archive = artifact(output, "teacher", "train", name)
    target = artifact(output, "clip_shards", "train", name, ".npy")
    marker = target.with_suffix(".json")
    source = read_json(archive.with_suffix(".json"))["sha256"]
    dtype = np.dtype(list(CLIP_FIELDS))
    if target.exists() and marker.is_file():
        receipt = read_json(marker)
        if (
            receipt["teacher"] != source
            or receipt["frames"] != count
            or sha256(target) != receipt["sha256"]
        ):
            raise ValueError(f"Clip shard does not match teacher: {name}")
        return
    arrays = archive_arrays(archive)
    validate_arrays(arrays, count)
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(".tmp")
    packed = np.lib.format.open_memmap(pending, mode="w+", dtype=dtype, shape=(count,))
    for field in dtype.names:
        packed[field] = arrays[field]
    packed.flush()
    del packed
    os.replace(pending, target)
    atomic_json(marker, dict(teacher=source, frames=count, sha256=sha256(target)))


def make_teacher(data, jobs, checkpoint, output, config=None):
    source = jobs / f"casl-flow-handoff-{COLD_JOB}"
    contract = identity(data, checkpoint, source, config)
    legacy = None
    if config is not None:
        previous = jobs / f"flow-student-teacher-{LEGACY_TEACHER}"
        legacy = verified_teacher(previous)
        reusable_teacher(contract, legacy)
        contract["legacy_teacher"] = dict(job=LEGACY_TEACHER, identity=digest(legacy))
    manifest = output / "manifest.json"
    if manifest.is_file() and read_json(manifest) != contract:
        raise ValueError("Teacher run identity changed")
    atomic_json(manifest, contract)
    sparse = sparse_source(jobs, contract)
    official = Official(checkpoint)
    gpu = official.jax.devices()[0].device_kind
    hardware = output / "teacher_environment.json"
    stamp = dict(
        gpu=gpu,
        jax=official.jax.__version__,
        sparse_job=ATTRIBUTION_JOB if sparse is not None else None,
    )
    if hardware.is_file() and read_json(hardware) != stamp:
        raise ValueError(
            "Teacher resume requires the same JAX version, GPU model and optional source"
        )
    atomic_json(hardware, stamp)
    from zea.agent.selection import GreedyEntropy

    selector = GreedyEntropy(14, 112, 112, 112, entropy_sigma=1)
    entropy = official.jax.jit(
        lambda particles: official.jax.numpy.sum(
            selector.compute_pixelwise_entropy(particles), axis=1
        )
    )
    coarse = Official.__new__(Official)
    coarse.adapter = Adapter(
        dict(CONFIG, checkpoint=str(checkpoint)),
        CoarseProfile("jax_coarse4", steps=4, dps=4).variant(),
    )
    coarse.jax = coarse.adapter.jax
    total = 0
    reused = 0
    for group, names in contract["groups"].items():
        for i, name in enumerate(names):
            file = artifact(output, "teacher", group, name)
            marker = file.with_suffix(".json")
            references = artifact(output, "references", group, name, ".json")
            if legacy is not None and name in legacy["files"]:
                if not marker.is_file() or (
                    group != "train" and not references.is_file()
                ):
                    reuse_case(previous, output, group, name)
                reused += 1
            if not committed(file):
                frames = frames_for(data, group, name)
                begin = time.perf_counter()
                cold, cold_hash = cold_archive(
                    source, group, name, frames, contract["seed"]
                )
                reuse = (
                    sparse_case(sparse, name)
                    if group == "train" and sparse is not None
                    else None
                )
                arrays, images, timing, borrowed = teacher_video(
                    official, frames, cold, entropy, reuse
                )
                details = dict(
                    case=name,
                    count=len(frames),
                    cold_sha256=cold_hash,
                    reused_frames=borrowed,
                    source_sparse_job=ATTRIBUTION_JOB if reuse is not None else None,
                    elapsed_s=time.perf_counter() - begin,
                    warm_action_s=timing[4:-1] or timing,
                )
                if group != "train":
                    details["native_quality"] = quality(frames, images, arrays["mask"])
                commit_array(file, arrays, **details)
            if group != "train" and not references.is_file():
                frames = frames_for(data, group, name)
                arrays = archive_arrays(file)
                cold = teacher_cold(arrays)
                details = read_json(marker)
                cm, cq, times, replay_s = reference_for(coarse, official, frames, cold)
                atomic_json(
                    references,
                    dict(
                        case=name,
                        frames=len(frames),
                        lines=14,
                        gpu=gpu,
                        teacher_case_sha=details["sha256"],
                        native=dict(
                            quality=details["native_quality"],
                            warm_action_s=details["warm_action_s"],
                            mask_sha=details["sha256"],
                        ),
                        coarse4=dict(
                            quality=cq,
                            warm_action_s=times,
                            replay_s=replay_s,
                            angle_count=int(cm.any(0).sum()),
                        ),
                    ),
                )
            total += contract["files"][name]["count"]
            if config is not None and group == "train":
                stage_clip_shard(output, name, contract["files"][name]["count"])
            if i == 0 or (i + 1) % 8 == 0 or i + 1 == len(names):
                emit(
                    "STUDENT_TEACHER",
                    group=group,
                    cases=i + 1,
                    total_cases=len(names),
                    frames_seen=total,
                )
    receipt = dict(
        identity=digest(contract),
        cases=sum(map(len, contract["groups"].values())),
        total_frames=total,
        training_frames=contract["training_frames"],
    )
    if config is not None:
        receipt.update(
            clip_shards=len(contract["groups"]["train"]), reused_cases=reused
        )
    atomic_json(output / "complete.json", receipt)
    emit("STUDENT_TEACHER_COMPLETE", frames=total, path=str(output))


def replay_engine(checkpoint, warm_steps):
    if warm_steps == 50:
        return Official(checkpoint)
    if warm_steps not in (4,8,16):
        raise ValueError("Unknown fixed-mask reconstruction step count")
    model = Official.__new__(Official)
    model.adapter = Adapter(
        dict(CONFIG, checkpoint=str(checkpoint)),
        CoarseProfile(f"jax_coarse{warm_steps}", steps=warm_steps, dps=warm_steps).variant(),
    )
    model.jax = model.adapter.jax
    return model


def evaluate(data, teacher, checkpoint, output, phase, round_number=None):
    contract = verified_teacher(teacher)
    current = {
        f.relative_to(checkpoint).as_posix(): sha256(f)
        for f in checkpoint.rglob("*")
        if f.is_file()
    }
    if current != contract["official"]:
        raise ValueError("Student evaluation backend must equal its frozen teacher")
    full_val = None
    if phase in ("validate-full", "existing-validate"):
        from .student_full_val import cache_for, is_formal_round, validation_contract

        full_val = validation_contract(teacher, contract)
        if phase == "validate-full" and not is_formal_round(full_val, round_number):
            raise ValueError("Unexpected formal validation round")
        label = f"round-{round_number}" if phase == "validate-full" else "existing"
        points = [(label, full_val["cases"], (2,))]
        phase = "validation"
    elif phase == "validate":
        if (
            contract["protocol"] not in (CLIP_PROTOCOL, *LARGE_PROTOCOLS)
            or round_number is None
            or round_number < 0
        ):
            raise ValueError("Validation requires a locked clip stage number")
        points = [(f"round-{round_number}", contract["learning_cases"], (2,))]
        phase = "develop"
    elif phase == "curve":
        points = [(str(n), contract["learning_cases"], (2,)) for n in MILESTONES]
        phase = "develop"
    elif phase == "develop":
        points = [("selected", contract["groups"]["develop"], (1, 2))]
    elif phase == "test":
        if contract["protocol"] not in LARGE_PROTOCOLS:
            raise ValueError("Full official test is reserved for the full protocol")
        nfe = (2,) if contract["protocol"] == MID_PROTOCOL else (1, 2)
        points = [("test", contract["groups"]["test"], nfe)]
    else:
        points = [("confirm", contract["groups"]["confirm"], (1, 2))]
    warm = full_val.get("warm_steps", 50) if full_val is not None else 50
    engine = replay_engine(checkpoint, warm)
    for label, names, steps_list in points:
        for steps in steps_list:
            section = f"{label}-{steps}nfe"
            for i, name in enumerate(names):
                file = artifact(output, "replay", section, name, ".json")
                acquired = artifact(output, "acquired", section, name)
                if file.is_file():
                    row = read_json(file)
                    if sha256(acquired) != row["acquired_sha"]:
                        raise ValueError("Committed acquisition changed")
                    continue
                if not committed(acquired):
                    raise ValueError(
                        f"Missing committed acquisition for {section} {name}"
                    )
                frames = frames_for(data, phase, name)
                if full_val is None:
                    reference = read_json(
                        artifact(teacher, "references", phase, name, ".json")
                    )
                    cold_file = artifact(teacher, "teacher", phase, name)
                    if (
                        reference["teacher_case_sha"]
                        != read_json(cold_file.with_suffix(".json"))["sha256"]
                    ):
                        raise ValueError("Reference and teacher case receipts differ")
                else:
                    reference = None
                    cold_file = artifact(cache_for(teacher), "teacher", phase, name)
                    if len(frames) != full_val["files"][name]["count"] or not committed(
                        cold_file
                    ):
                        raise ValueError(
                            "Invalid complete validation video or cold state"
                        )
                cold = saved_cold(cold_file)
                acquired_values = archive_arrays(acquired)
                masks = acquired_values["mask"]
                observed = (
                    acquired_values["measurement"]
                    if full_val is None
                    else restore_validation_trace(
                        acquired_values,
                        read_json(acquired.with_suffix(".json")),
                        frames,
                        fingerprint(data / "val" / name),
                    )
                )
                if int(acquired_values["seed"]) != int(cold["seed"]) or (
                    full_val is None
                    and not np.array_equal(
                        observed, np.where(masks[:, None, :, None], frames, 0)
                    )
                ):
                    raise ValueError(
                        "The replay inputs do not match physically acquired lines"
                    )
                prediction, _, seconds = replay(engine, cold, masks, observed)
                scores = quality(frames, prediction, masks)
                times = acquired_values["action_s"].tolist()
                q = dict(
                    case=name,
                    frames=len(frames),
                    lines=14,
                    quality=scores,
                    warm_action_s=times[4:] or times,
                    cold_s=float(cold["seconds"]),
                    bridge_s=float(acquired_values["bridge_s"]),
                    replay_s=seconds,
                    stream_s=float(acquired_values["stream_s"]),
                    student_peak_cuda_bytes=int(acquired_values["peak_cuda_bytes"]),
                    acquired_sha=sha256(acquired),
                    references=reference,
                    actual_lines=masks.sum(1).tolist(),
                    warm_steps=warm,
                )
                atomic_json(file, q)
                if i in (0, len(names) - 1) or (i + 1) % 8 == 0:
                    emit(
                        "STUDENT_CASL_REPLAY",
                        section=section,
                        cases=i + 1,
                        total=len(names),
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=(
            "teacher",
            "curve",
            "validate",
            "validate-full",
            "existing-validate",
            "develop",
            "confirm",
            "test",
        ),
    )
    for key in ("data", "jobs", "checkpoint", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--round", type=int)
    a = p.parse_args()
    if a.stage == "teacher":
        make_teacher(
            a.data,
            a.jobs,
            a.checkpoint,
            a.output,
            read_json(a.config) if a.config else None,
        )
    else:
        evaluate(a.data, a.teacher, a.checkpoint, a.output, a.stage, a.round)
