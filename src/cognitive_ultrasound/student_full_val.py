"""Persistent full-val membership and shared cold starts for the full student jobs."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np

from .acceleration_cohort import lock_cohort
from .config import ROOT
from .hybrid_casl import Official
from .hybrid_contract import case_file, official_seed, truth
from .preparation.common import atomic_json, digest, emit, read_json
from .provenance import sha256
from .speedbench import fingerprint
from .student_casl import cold_archive
from .student_protocol import (
    MID_PROTOCOL,
    LARGE_PROTOCOLS,
    archive_arrays,
    artifact,
    commit_array,
    committed,
    verified_teacher,
)

POLICY = "casl-student-full-val-500-epoch-v1"
MID_POLICY = "casl-student-1024-val100-coarse4-v1"


def validation_spec(teacher_contract):
    if teacher_contract.get("protocol") == MID_PROTOCOL:
        return dict(
            policy=MID_POLICY,
            count=100,
            warm_steps=4,
            cohort="student_1024.yaml",
            config="student_1024_validation.json",
        )
    return dict(
        policy=POLICY,
        count=500,
        warm_steps=50,
        cohort="student_full.yaml",
        config="student_full_validation.json",
    )


def schedule(teacher_contract, config=None):
    cfg = (
        read_json(ROOT / "configs" / validation_spec(teacher_contract)["config"])
        if config is None
        else config
    )
    every = cfg["validation_every_epochs"]
    max_epochs = cfg["max_epochs"]
    snapshots = cfg["snapshots_per_epoch"]
    if any(
        type(value) is not int or value <= 0 for value in (every, max_epochs, snapshots)
    ):
        raise ValueError(
            "Set the agreed maximum epochs before submitting full students"
        )
    for key in ("minimum_validations", "patience", "lr_plateau_patience"):
        if key not in cfg:
            continue
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError("Invalid full-validation early-stop count")
    threshold = cfg["min_psnr_improvement_db"]
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Expected a positive minimum PSNR improvement")
    if "lr_factor" in cfg and (
        not 0 < cfg["lr_factor"] < 1
        or not 0
        < cfg["min_learning_rate"]
        <= teacher_contract["clip_config"]["learning_rate"]
    ):
        raise ValueError("Invalid full-validation learning-rate schedule")
    patients = len(teacher_contract["groups"]["train"])
    batch = teacher_contract["clip_config"]["batch"]
    pool = teacher_contract["pool_cases"]
    if pool % batch:
        raise ValueError("Case pool must be batch aligned")
    # FullClipCorpus traverses each case pool four times and fills each final batch.
    updates_per_epoch = 4 * ((patients + batch - 1) // batch)
    if (
        max_epochs % every
        or max_epochs // every < cfg["minimum_validations"]
        or updates_per_epoch % snapshots
    ):
        raise ValueError(
            "Validation budget or snapshots must align with epoch boundaries"
        )
    return dict(
        **cfg,
        updates_per_epoch=updates_per_epoch,
        validation_interval=updates_per_epoch * every,
        max_updates=updates_per_epoch * max_epochs,
        snapshot_interval=updates_per_epoch // snapshots,
    )


def cache_for(teacher):
    return teacher / "full_validation"


@contextmanager
def file_lock(path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def make_lock(data, teacher, teacher_contract):
    spec = validation_spec(teacher_contract)
    population = lock_cohort(
        ROOT / "configs" / spec["cohort"], ROOT / "configs/splits/split.yaml"
    )
    names = population["cases"]["development"]
    if teacher_contract["protocol"] == MID_PROTOCOL:
        names = names[104:204]
    if (
        teacher_contract["protocol"] not in LARGE_PROTOCOLS
        or teacher_contract["cohort"] != population["identity"]
        or len(names) != spec["count"]
        or set(names) & set(teacher_contract["groups"]["train"])
        or set(names) & set(teacher_contract["groups"]["test"])
        or Path(teacher_contract["data"]) != data.resolve()
    ):
        raise ValueError("Invalid or overlapping official validation cohort")
    records = {}
    for name in names:
        path = data / "val" / name
        with h5py.File(path) as z:
            count = z["data/image"].shape[0]
        records[name] = dict(count=count, file=fingerprint(path))
    return dict(
        protocol=spec["policy"],
        warm_steps=spec["warm_steps"],
        teacher=digest(teacher_contract),
        cases=names,
        files=records,
        schedule=schedule(teacher_contract),
        frames=sum(v["count"] for v in records.values()),
        seed=teacher_contract["seed"],
    )


def validation_contract(teacher, contract, *, ready=True):
    root = cache_for(teacher)
    record = read_json(root / "manifest.json")
    spec = validation_spec(contract)
    if (
        record["teacher"] != digest(contract)
        or record["protocol"] != spec["policy"]
        or record.get("warm_steps", 50) != spec["warm_steps"]
        or record["schedule"] != schedule(contract)
        or len(record["cases"]) != spec["count"]
        or len(set(record["cases"])) != spec["count"]
        or set(record["cases"]) != set(record["files"])
    ):
        raise ValueError("Unexpected full validation identity")
    if ready and read_json(root / "complete.json") != dict(
        identity=digest(record), cases=spec["count"], frames=record["frames"]
    ):
        raise ValueError("Incomplete validation cold-start cache")
    return record


def training_contract(teacher, contract):
    if contract["protocol"] not in LARGE_PROTOCOLS:
        raise ValueError("Full-video validation requires the locked full teacher")
    lock = validation_contract(teacher, contract)
    return dict(
        contract,
        clip_config={**contract["clip_config"], **lock["schedule"]},
        full_validation=lock["protocol"],
        validation_case_count=len(lock["cases"]),
        validation_warm_steps=lock.get("warm_steps", 50),
        learning_cases=lock["cases"],
        validation_files=lock["files"],
        full_validation_identity=digest(lock),
    )


def verify_selection(output, lock):
    selected = read_json(output / "selected.json")
    curve = selected["curve"]
    cfg = lock["schedule"]
    interval = cfg["validation_interval"]
    if (
        selected.get("validation_policy") != lock.get("protocol", POLICY)
        or not cfg["minimum_validations"]
        <= len(curve)
        <= cfg["max_updates"] // interval
        or [row["updates"] for row in curve]
        != [interval * i for i in range(1, len(curve) + 1)]
        or any(
            row["cases"] != len(lock.get("cases", range(500)))
            or row["validation_frames"] != lock["frames"]
            or row["validation_identity"] != digest(lock)
            for row in curve
        )
    ):
        raise ValueError("The candidate has no qualifying full-validation selection")
    best = max(curve, key=lambda row: row["quality"]["all"]["psnr"])
    if (
        best["stage"] != selected["milestone"]
        or best["checkpoint_sha256"] != selected["checkpoint_sha256"]
        or selected["checkpoint_sha256"] != sha256(output / "selected.pt")
    ):
        raise ValueError(
            "The locked model is not the highest PSNR full-validation checkpoint"
        )
    return selected, best


def is_formal_round(lock, number):
    cfg = lock["schedule"]
    return (
        number is not None
        and 1 <= number <= cfg["max_updates"] // cfg["validation_interval"]
    )


def build(data, jobs, teacher, checkpoint, candidate):
    contract = verified_teacher(teacher)
    weight = {
        f.relative_to(checkpoint).as_posix(): sha256(f)
        for f in checkpoint.rglob("*")
        if f.is_file()
    }
    if weight != contract["official"]:
        raise ValueError("Validation cold start must use the original official weights")
    root = cache_for(teacher)
    with file_lock(root / "manifest.lock"):
        if not (root / "manifest.json").is_file():
            atomic_json(root / "manifest.json", make_lock(data, teacher, contract))
        lock = validation_contract(teacher, contract, ready=False)
    if (root / "complete.json").is_file():
        validation_contract(teacher, contract)
        return
    source = jobs / f"casl-flow-handoff-{contract['cold_job']}"
    if sha256(source / "manifest.json") != contract["cold_source_manifest"]:
        raise ValueError("Archived validation cold source changed")
    engine = None
    order = lock["cases"]
    shift = (
        len(order)
        * {"a-small": 0, "a-large": 1, "b-small": 2, "c-small": 3, "existing": 0}[
            candidate
        ]
        // 4
    )
    for i, name in enumerate(order[shift:] + order[:shift], 1):
        path = artifact(root, "teacher", "validation", name)
        if not path.with_suffix(".json").is_file():
            with file_lock(path.with_suffix(".lock")):
                if not committed(path):
                    first = truth(data, "development", name, 2)
                    previous = case_file(source / "cold", "development", name)
                    if previous.is_file():
                        fresh, old_sha = cold_archive(
                            source, "development", name, first, lock["seed"]
                        )
                    else:
                        if engine is None:
                            engine = Official(checkpoint)
                        fresh = engine.cold(first[0], official_seed(lock["seed"], name))
                        old_sha = None
                    mask = fresh["mask"]
                    values = {f"cold_{k}": v for k, v in fresh.items()}
                    values.update(
                        seed=fresh["seed"],
                        mask=mask[None],
                        posterior=fresh["resume_posterior_samples"][..., -1][None],
                        measurements=fresh["measurement"][:, mask, 0].T[None],
                    )
                    commit_array(
                        path,
                        values,
                        case=name,
                        frames=lock["files"][name]["count"],
                        source_sha=old_sha,
                    )
        if i == 1 or i % 50 == 0:
            emit("FULL_VAL_COLD", candidate=candidate, cases=i, total=len(order))
    with file_lock(root / "manifest.lock"):
        if not (root / "complete.json").is_file():
            for name in order:
                path = artifact(root, "teacher", "validation", name)
                marker = read_json(path.with_suffix(".json"))
                if (
                    not path.is_file()
                    or marker["case"] != name
                    or marker["frames"] != lock["files"][name]["count"]
                ):
                    raise ValueError(f"Incomplete validation case {name}")
            atomic_json(
                root / "complete.json",
                dict(identity=digest(lock), cases=len(order), frames=lock["frames"]),
            )


def read_case(teacher, lock, data, name):
    file = artifact(cache_for(teacher), "teacher", "validation", name)
    if (
        not committed(file)
        or fingerprint(data / "val" / name) != lock["files"][name]["file"]
    ):
        raise ValueError(f"Validation source changed: {name}")
    arrays = archive_arrays(file)
    if int(arrays["seed"]) != official_seed(lock["seed"], name) or arrays[
        "posterior"
    ].shape != (1, 2, 112, 112):
        raise ValueError(f"Invalid validation cold start: {name}")
    return arrays


def main():
    parser = argparse.ArgumentParser()
    for key in ("data", "jobs", "checkpoint", "teacher"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--candidate", required=True)
    a = parser.parse_args()
    build(a.data, a.jobs, a.teacher, a.checkpoint, a.candidate)


if __name__ == "__main__":
    main()
