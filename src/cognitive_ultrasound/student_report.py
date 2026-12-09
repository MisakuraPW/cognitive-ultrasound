"""Development receipts, paired closed-loop results, and small checked bundles."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from .preparation.common import atomic_json, digest, emit, read_json
from .provenance import sha256
from .student_flow import StudentFlow
from .student_protocol import (
    CANDIDATES,
    CLIP_PROTOCOL,
    LARGE_PROTOCOLS,
    MID_PROTOCOL,
    METRICS,
    action_stats,
    artifact,
    grouped_quality,
    pair_quality,
    report_bundle,
    verified_teacher,
)


def confidence(rows):
    values = np.asarray([[r[m] for m in METRICS] for r in rows])
    if not np.isfinite(values).all():
        raise FloatingPointError("Invalid paired student scores")
    pick = np.random.default_rng(407).integers(len(values), size=(2000, len(values)))
    samples = values[pick].mean(1)
    return {
        metric: dict(
            mean=float(values[:, i].mean()),
            ci95=np.quantile(samples[:, i], [0.025, 0.975]).tolist(),
        )
        for i, metric in enumerate(METRICS)
    }


def mode_summary(output, label, names, steps, weight_hash, gpu):
    section = f"{label}-{steps}nfe"
    rows = []
    for name in names:
        case = read_json(artifact(output, "replay", section, name, ".json"))
        fit = read_json(artifact(output, "acquired", section, name, ".json"))
        if (
            case["case"] != name
            or fit["checkpoint"] != weight_hash
            or fit["gpu"] != gpu
            or fit["steps"] != steps
            or case["lines"] != 14
            or (label=="test" and case.get("warm_steps")!=50)
            or any(n != 14 for n in case["actual_lines"])
        ):
            raise ValueError("Student case lineage, weight, or scope changed")
        rows.append(case)
    result = dict(
        cases=len(rows),
        frames=sum(r["frames"] for r in rows),
        quality=grouped_quality(rows),
        action=action_stats(rows),
        cold_s=float(np.mean([r["cold_s"] for r in rows])),
        readout_cold_s=float(np.mean([r["bridge_s"] for r in rows])),
        replay_s=float(np.mean([r["replay_s"] for r in rows])),
        rows=rows,
        peak_cuda_bytes=max(r["student_peak_cuda_bytes"] for r in rows),
        stream_s=float(np.mean([r["stream_s"] for r in rows])),
        end_to_end_s=float(
            np.mean([r["cold_s"] + r["stream_s"] + r["replay_s"] for r in rows])
        ),
        end_to_end_fps=float(
            sum(r["frames"] for r in rows)
            / sum(r["cold_s"] + r["stream_s"] + r["replay_s"] for r in rows)
        ),
    )
    pairs = {}
    references = {}
    reference_gpus = sorted({r["references"]["gpu"] for r in rows})
    for control in ("native", "coarse4"):
        if control not in rows[0]["references"]:
            continue
        baseline = [
            dict(
                case=r["case"],
                frames=r["frames"],
                lines=r["lines"],
                **r["references"][control],
            )
            for r in rows
        ]
        pairs[control] = pair_quality(rows, baseline)
        references[control] = dict(
            quality=grouped_quality(baseline),
            action=action_stats(baseline),
            gpu=reference_gpus,
            same_gpu_model=reference_gpus == [gpu],
            paired_delta=confidence(pairs[control]),
        )
    result.update(pairs=pairs, references=references)
    return result


def summarize(teacher, output, candidate, phase):
    lock = verified_teacher(teacher)
    if phase in ("develop", "test"):
        gpu = read_json(output / "model_run.json")["gpu"]
        selection = read_json(output / "selected.json")
        weight = output / "selected.pt"
        lineage = dict(
            curve=selection["curve"],
            selected_milestone=selection["milestone"],
            training=read_json(output / "training.json"),
        )
        if lock.get("protocol") in (CLIP_PROTOCOL, *LARGE_PROTOCOLS):
            lineage.update(
                selected_round=selection["milestone"], stop=selection["stop"]
            )
        label = "selected" if phase == "develop" else "test"
    else:
        receipt = read_json(output / "confirmation_source.json")
        weight = Path(receipt["folder"]) / "selected.pt"
        lineage = dict(source=receipt)
        first = lock["groups"]["confirm"][0]
        gpu = read_json(artifact(output, "acquired", "confirm-2nfe", first, ".json"))[
            "gpu"
        ]
        label = "confirm"
    names = lock["groups"][phase]
    weight_hash = sha256(weight)
    result = dict(
        candidate=candidate,
        protocol=lock.get("protocol"),
        teacher=digest(lock),
        gpu=gpu,
        parameters=StudentFlow(candidate).counts(),
        modes={
            str(s): mode_summary(output, label, names, s, weight_hash, gpu)
            for s in (
                (2,)
                if phase == "test" and lock.get("protocol") == MID_PROTOCOL
                else (1, 2)
            )
        },
        allocation_stage_seconds=int(os.environ.get("CASL_STUDENT_STAGE_SECONDS", "0")),
        **lineage,
    )
    file = (
        output
        / {
            "develop": "development.json",
            "confirm": "confirmation.json",
            "test": "test.json",
        }[phase]
    )
    atomic_json(file, result)
    full_development = lock.get("protocol") in LARGE_PROTOCOLS and phase == "develop"
    table = output / (
        "development_case_pairs.csv" if full_development else "case_pairs.csv"
    )
    temp = table.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["nfe", "reference", "case", *METRICS])
        for steps, mode in result["modes"].items():
            for baseline, paired in mode["pairs"].items():
                writer.writerows(
                    (steps, baseline, r["case"], *(r[m] for m in METRICS))
                    for r in paired
                )
    temp.replace(table)
    if not full_development:
        members = [file.name, table.name]
        if phase == "test":
            members.extend(
                ["selected.json", "independent.json", "runtime/cache_calibration.json"]
            )
            if (output / "development_complete.json").is_file():
                members.extend(["development.json", "development_case_pairs.csv"])
        report_bundle(output, members)
    atomic_json(
        output / ("development_complete.json" if full_development else "complete.json"),
        dict(
            candidate=candidate,
            result_sha256=sha256(file),
            checkpoint_sha256=weight_hash,
            group=phase,
            cases=len(names),
        ),
    )
    emit("STUDENT_COMPLETE", candidate=candidate, group=phase, cases=len(names))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("develop", "confirm", "test"))
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--candidate", choices=CANDIDATES, required=True)
    a = p.parse_args()
    summarize(a.teacher, a.output, a.candidate, a.phase)
