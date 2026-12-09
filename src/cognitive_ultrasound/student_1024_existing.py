"""Apply the frozen 512-case models to the same 100-case four-step validation."""

import argparse
from pathlib import Path

from .fast_belief.runner import configure
from .preparation.common import atomic_json, digest, emit, read_json
from .provenance import sha256
from .student_flow import StudentFlow
from .student_full_val import validation_contract
from .student_protocol import (
    CANDIDATES,
    MID_PROTOCOL,
    action_stats,
    artifact,
    grouped_quality,
    report_bundle,
    verified_teacher,
)
from .student_train import run_acquisition

OLD_JOBS = dict(zip(CANDIDATES, range(1932242, 1932248), strict=True))


def weight_for(jobs, name, teacher):
    job = OLD_JOBS[name]
    root = jobs / f"flow-student-v2-{name}-1932241-{job}"
    receipt = read_json(root / "complete.json")
    summary = read_json(root / "development.json")
    weight = root / "selected.pt"
    if (
        receipt["candidate"] != name
        or receipt["checkpoint_sha256"] != sha256(weight)
        or receipt["result_sha256"] != sha256(root / "development.json")
        or summary["teacher"] != teacher["source_teacher"]
    ):
        raise ValueError("Existing 512-case weight has different provenance")
    return weight, dict(job=job, checkpoint_sha256=receipt["checkpoint_sha256"])


def context(jobs, teacher, output):
    lock = verified_teacher(teacher)
    if lock["protocol"] != MID_PROTOCOL:
        raise ValueError("Existing weights require the independent 1024 protocol")
    val = validation_contract(teacher, lock)
    weights = {n: weight_for(jobs, n, lock) for n in CANDIDATES}
    record = dict(
        teacher=digest(lock),
        validation=digest(val),
        weights={n: item[1] for n, item in weights.items()},
    )
    file = output / "existing_run.json"
    if file.is_file() and read_json(file) != record:
        raise ValueError("Existing-weight comparison changed identity")
    atomic_json(file, record)
    return lock, val, weights, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("acquire", "report"))
    for k in ("data", "jobs", "teacher", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--candidate", choices=CANDIDATES)
    a = parser.parse_args()
    lock, val, weights, record = context(a.jobs, a.teacher, a.output)
    if a.stage == "acquire":
        device = configure(False, 3)
        weight, _ = weights[a.candidate]
        model = StudentFlow(a.candidate, stable=True).to(device)
        run_acquisition(
            model,
            a.teacher,
            a.output / a.candidate,
            lock,
            a.data,
            device,
            "existing",
            "validation",
            val["cases"],
            weight,
            (2,),
            validation=val,
        )
        return
    modes = {}
    for name, (_, source) in weights.items():
        root = a.output / name
        rows = []
        for case in val["cases"]:
            row = read_json(artifact(root, "replay", "existing-2nfe", case, ".json"))
            receipt = read_json(
                artifact(root, "acquired", "existing-2nfe", case, ".json")
            )
            if (
                row["case"] != case
                or row["frames"] != val["files"][case]["count"]
                or row["warm_steps"] != 4
                or row["acquired_sha"] != receipt["sha256"]
                or receipt["checkpoint"] != source["checkpoint_sha256"]
            ):
                raise ValueError("Existing-weight paired validation receipt mismatch")
            rows.append(row)
        modes[name] = dict(
            rows=rows,
            quality=grouped_quality(rows),
            action=action_stats(rows),
            replay_s=sum(r["replay_s"] for r in rows),
        )
    result = dict(
        **record,
        cases=len(val["cases"]),
        frames=val["frames"],
        nfe=2,
        warm_steps=4,
        candidates=modes,
    )
    atomic_json(a.output / "summary.json", result)
    report_bundle(a.output, ["summary.json"])
    atomic_json(
        a.output / "complete.json",
        dict(teacher=digest(lock), sha256=sha256(a.output / "summary.json")),
    )
    emit("STUDENT_1024_EXISTING_COMPLETE", cases=len(val["cases"]), models=len(modes))


if __name__ == "__main__":
    main()
