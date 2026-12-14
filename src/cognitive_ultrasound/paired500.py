"""Locked 500-case confirmation. No fitting, model selection or teacher generation."""

from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from .belief_lock import locked, bind, TEACHER, WEIGHT
from .student_protocol import (
    artifact,
    committed,
    commit_array,
    archive_arrays,
    read_case,
)
from .preparation.common import atomic_json, read_json, digest, read_frames
from .provenance import sha256
from .hybrid_contract import official_seed
from .speedbench import measurements
from .coupled_solver import Solver, VIVIT
from .coupled_run import solve, project

ARMS = {
    "official": 50,
    **{
        f"{method}{steps}": steps
        for steps in (4, 8, 16)
        for method in ("seq", "mean", "prior")
    },
    "retain": 4,
    "retain_flat": 4,
    "vivit": 4,
}
READS = {
    "now": (0, False),
    "late1": (1, False),
    "late2": (2, False),
    "fuse1": (1, True),
    "fuse2": (2, True),
}
SCORES = ("psnr", "ssim", "mae", "temporal")


def cohort(c, v):
    names = c["groups"]["test"]
    lengths = [c["files"][n]["count"] for n in names]
    if (
        len(names) != 500
        or len(set(names)) != 500
        or set(names) & set(v["cases"] + c["groups"]["train"])
        or c["cold_job"] != 1918945
        or sum(lengths) != 88167
        or sorted(k for k in lengths if k < 64) != [28, 44, 50, 51, 53]
    ):
        raise ValueError("Unexpected official test split")
    return {n: min(k, 64) for n, k in zip(names, lengths)}


def verify_cold(root, c, data, n):
    values = read_case(root, c, data, "test", n)
    path = artifact(root, "teacher", "test", n)
    sha = read_json(path.with_suffix(".json"))["sha256"]
    ref = read_json(artifact(root, "references", "test", n, ".json"))
    cold = {k[5:]: v for k, v in values.items() if k.startswith("cold_")}
    if (
        ref["case"] != n
        or ref["teacher_case_sha"] != sha
        or ref["frames"] != c["files"][n]["count"]
        or int(cold["seed"]) != official_seed(c["seed"], n)
        or not np.array_equal(cold["valid"], [False, False, True])
        or cold["resume_posterior_samples"].shape != (2, 112, 112, 3)
        or not np.array_equal(
            values["posterior"][0], cold["resume_posterior_samples"][..., 2]
        )
    ):
        raise ValueError("Cold seed, slot or receipt mismatch")
    return cold, sha


def check_history(base, n, count, fm, x, seed):
    file = artifact(base, "acquired", "test-2nfe", n)
    receipt = read_json(file.with_suffix(".json"))
    old = read_json(artifact(base, "replay", "test-2nfe", n, ".json"))
    if (
        receipt["case"] != n
        or receipt["checkpoint"] != WEIGHT
        or receipt["steps"] != 2
        or old["acquired_sha"] != receipt["sha256"]
        or not committed(file)
    ):
        raise ValueError("Wrong historical F0")
    with np.load(file, allow_pickle=False) as h:
        if (
            int(h["seed"]) != seed
            or h["mask"].shape != (count, 112)
            or not np.array_equal(h["mask"][: len(x)], fm["mask"])
            or not np.array_equal(
                h["measurement"][: len(x), ..., 0],
                np.where(fm["mask"][:, None], x, 0.0),
            )
        ):
            raise ValueError("F0 test archive diverged: " + n)
    return receipt["sha256"]


def feature_phase(out, data, phase):
    from .forecast_policy import assets, HEAD, tensors, tick
    from .coupled_cache import prepare

    root, base, c, v = locked(out, data)
    lengths = cohort(c, v)
    _, _, _, device, model, head, _, run = assets(out, data)
    lock = dict(
        cases=c["groups"]["test"],
        lengths=lengths,
        arms=ARMS,
        reads=list(READS),
        teacher=TEACHER,
        checkpoint=WEIGHT,
        predictor=HEAD,
        vivit=VIVIT,
        source=run,
        revision=(out / "revision.txt").read_text().strip(),
        seed=c["seed"],
        pilot=8,
        fold="test",
        cap=64,
        cold=500,
        particles=2,
        policy_particles=4,
        nfe=2,
        lines=14,
    )
    bind(out, lock)
    for i, n in enumerate(lock["cases"][:8] if phase == "pilot" else lock["cases"]):
        dest = out / "fm" / (n + ".npz")
        if committed(dest):
            if read_json(dest.with_suffix(".json"))["lock"] != digest(lock):
                raise ValueError(n)
            continue
        start = tick(device)
        cold, sha = verify_cold(root, c, data, n)
        x = read_frames({"data_root": data}, "test", n, lengths[n])[..., 0]
        frames, init = tensors(
            (
                x,
                cold["resume_posterior_samples"][..., 2][None],
                cold["mask"][None],
                cold["measurement"][..., 0][None],
            ),
            device,
        )
        t = tick(device)
        fm = prepare(model, head, frames, init, n)
        seconds = tick(device) - t
        if fm["z"].shape != (len(x), 4, 56, 112) or not np.isfinite(fm["prior"]).all():
            raise ValueError(n)
        old = check_history(base, n, c["files"][n]["count"], fm, x, int(cold["seed"]))
        # Exactly the FP32 sufficient statistics used by the specified methods.
        commit_array(
            dest,
            dict(
                mean=fm["z"].mean(1),
                sd=fm["z"].std(1),
                forecast=fm["prior"].mean(1),
                mask=fm["mask"],
                action_s=fm["action_s"],
            ),
            case=n,
            lock=digest(lock),
            cold=sha,
            history=old,
            forecast_s=float(fm["forecast_s"]),
            fm_and_prediction_s=seconds,
            total_s=tick(device) - start,
        )
        if i < 2 or (i + 1) % 25 == 0:
            print("F0_VERIFIED", i + 1, n, len(x), flush=True)


def summaries(images, a, truth):
    # Each unique readout is scored once. Use prefixes of the frame-level metrics
    # for the common target range, truncating temporal differences as well.
    n = len(truth)
    result = {}
    for label, (lag, fuse) in READS.items():
        t = np.arange(1, n - lag)
        if fuse:
            raw = np.mean([images[t + j, ..., 2 - j] for j in range(lag + 1)], axis=0)
        else:
            raw = images[t + lag, ..., 2 - lag]
        pred = project(raw, a, t)
        per = [
            measurements(
                truth[i],
                p[..., None],
                np.broadcast_to(a["mask"][i, None, :, None], truth[i].shape),
            )
            for i, p in zip(t, pred)
        ]
        change = np.abs(np.diff(pred - truth[t, ..., 0], axis=0)).mean((1, 2))

        def reduce(count):
            return dict(
                targets=count,
                psnr=float(np.mean([q["psnr"] for q in per[:count]])),
                ssim=float(np.mean([q["ssim"] for q in per[:count]])),
                mae=float(np.mean([q["unobserved_mae"] for q in per[:count]])),
                temporal=float(change[: count - 1].mean()),
            )

        result[label] = reduce(len(t))
        result["aligned_" + label] = reduce(n - 3)
    return result


def assess(solver, a, cold, truth):
    count = len(truth)
    if (
        a["mask"].shape != (count, 112)
        or not (a["mask"].sum(1) == 14).all()
        or not np.array_equal(a["mask"][0], cold["mask"])
        or not np.array_equal(a["obs"][0], cold["measurement"][..., 0])
    ):
        raise ValueError("Invalid common observations")
    a["keys"] = np.asarray(solver.keys(cold["resume_seed"]))[: count - 1]
    if a["keys"].shape != (count - 1, 2):
        raise ValueError("RNG mismatch")
    timing = {}
    scores = {}
    for arm, steps in ARMS.items():
        images, _, info = solve(solver, a, cold, arm, [steps] * (count - 1))
        if info["spread"] <= 0 or not np.isfinite(images).all() or info["ms"] <= 0:
            raise FloatingPointError(arm)
        start = perf_counter()
        scores[arm] = summaries(images, a, truth)
        timing[arm] = dict(**info, score_s=perf_counter() - start)
    return scores, timing


def evaluate(out, data, phase, checkpoint):
    started = perf_counter()
    root, _, c, v = locked(out, data)
    lock = read_json(out / "model_run.json")
    if (
        lock["arms"] != ARMS
        or lock["lengths"] != cohort(c, v)
        or lock["cases"] != c["groups"]["test"]
        or {
            p.relative_to(checkpoint).as_posix(): sha256(p)
            for p in checkpoint.rglob("*")
            if p.is_file()
        }
        != c["official"]
    ):
        raise ValueError("Inputs changed")
    if phase == "rest" and read_json(out / "pilot.json")["lock"] != digest(lock):
        raise ValueError("Missing pilot")
    solver = None
    times = []
    for i, n in enumerate(lock["cases"][:8] if phase == "pilot" else lock["cases"]):
        dest = out / "cases" / (n + ".json")
        path = out / "fm" / (n + ".npz")
        receipt = read_json(path.with_suffix(".json"))
        if (
            receipt["lock"] != digest(lock)
            or not committed(path)
            or receipt["case"] != n
        ):
            raise ValueError(n)
        if dest.exists():
            row = read_json(dest)
            if (
                row["fm"] != receipt
                or row["case"] != n
                or set(row["scores"]) != set(ARMS)
            ):
                raise ValueError("Corrupt partial result")
        else:
            if solver is None:
                solver = Solver(
                    checkpoint, out.parent / "seqdiff-core-1870393/vivit/best.keras"
                )
            start = perf_counter()
            cold, sha = verify_cold(root, c, data, n)
            if sha != receipt["cold"]:
                raise ValueError("Mutated cold state")
            a = archive_arrays(path)
            # The previous implementation averages four priors. Same reduction was cached before disk I/O.
            a["prior"] = a.pop("forecast")[:, None]
            truth = read_frames({"data_root": data}, "test", n, lock["lengths"][n])
            a["obs"] = np.where(a["mask"][:, None], truth[..., 0], 0.0)
            scores, timing = assess(solver, a, cold, truth)
            row = dict(
                case=n,
                frames=len(truth),
                fm=receipt,
                scores=scores,
                timing=timing,
                action_ms=1000 * float(a["action_s"].mean()),
                action_s=float(a["action_s"].sum()),
                cold_s=float(cold["seconds"]),
                seconds=perf_counter() - start,
            )
            atomic_json(dest, row)
            print(
                "TEST_CASE",
                i + 1,
                500,
                n,
                len(truth),
                round(row["seconds"], 2),
                flush=True,
            )
        times.append(row["seconds"] + receipt["total_s"])
    if phase == "pilot" and not (out / "pilot.json").exists():
        pilot = dict(
            lock=digest(lock),
            included=len(times),
            remaining=492,
            remaining_h=float(np.mean(times[1:]) * 492 / 3600),
            compilation=solver.compilation if solver else {},
            elapsed=perf_counter() - started,
        )
        atomic_json(out / "pilot.json", pilot)
        print("PILOT_INCLUDED", pilot, flush=True)
    elif phase == "rest":
        print("TEST_COMPLETE", len(times), sum(times), flush=True)


if __name__ == "__main__":
    cmd, out, data, phase, *args = sys.argv[1:]
    if phase not in ("pilot", "rest"):
        raise ValueError(phase)
    if cmd == "feature":
        feature_phase(Path(out), Path(data), phase)
    elif cmd == "evaluate":
        evaluate(Path(out), Path(data), phase, Path(args[0]))
    else:
        raise ValueError(cmd)
