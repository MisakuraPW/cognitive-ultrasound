"""Frozen, fixed-acquisition comparisons. All images are normalized polar intensities."""

from pathlib import Path
import sys, shutil
from time import perf_counter
import numpy as np
from .belief_lock import locked
from .student_full_val import read_case
from .student_protocol import committed, archive_arrays, commit_array
from .preparation.common import atomic_json, read_json, digest, read_frames
from .speedbench import measurements
from .provenance import sha256
from .coupled_solver import Solver, blend, VIVIT

ARMS = {
    "official": 50,
    "seq4": 4,
    "seq8": 8,
    "vivit": 4,
    "mean4": 4,
    "mean8": 8,
    "particles4": 4,
    "particles8": 8,
    "prior4": 4,
    "prior8": 8,
    "uniform": 4,
    "confidence": 4,
    "permute": 4,
    "retain_flat": 4,
    "matched": 6,
    "retain": 4,
    "retain_shuffle": 4,
    "windows": 4,
    "batch": 4,
    "mean16": 16,
}
DYNAMIC = ("alternate", "dispersion", "residual", "value")
LATE = ("official", "windows", "mean4")
UNIFORM = np.float32(0.12)


def acquire(out, root, v, data, n, run):
    file = out / "fm" / (n + ".npz")
    if not committed(file) or read_json(file.with_suffix(".json"))["run"] != run:
        raise ValueError(n)
    a = archive_arrays(file)
    cold = {
        k[5:]: value
        for k, value in read_case(root, v, data, n).items()
        if k.startswith("cold_")
    }
    truth = read_frames({"data_root": data}, "val", n, 64)
    if (
        a["mask"].shape != (64, 112)
        or not (a["mask"].sum(1) == 14).all()
        or not np.array_equal(a["mask"][0], cold["mask"])
        or a["z"].shape != (64, 4, 56, 112)
        or a["prior"].shape != a["z"].shape
        or not np.isfinite(a["features"]).all()
    ):
        raise ValueError("Bad common trajectory")
    a["obs"] = np.where(a["mask"][:, None], truth[..., 0], 0.0)
    if not np.array_equal(a["obs"][0], cold["measurement"][..., 0]):
        raise ValueError("Cold mismatch")
    if not np.array_equal(
        cold["resume_posterior_samples"][..., -1],
        cold["resume_belief_distribution"][..., 0],
    ):
        raise ValueError("Wrong cold slot")
    a["mean"] = a["z"].mean(1)
    a["sd"] = a["z"].std(1)
    return a, cold, truth


def inputs(a, t):
    indices = np.arange(t - 2, t + 1)
    ix = np.maximum(indices, 0)
    mask = (a["mask"][ix] & (indices[:, None] >= 0)).T
    obs = np.where(mask[None], a["obs"][ix].transpose(1, 2, 0), 0.0)
    return obs, np.broadcast_to(mask[None], obs.shape).astype(np.float32)


def windows(a, t):
    # Collapse antithetic children by parent at each true time. No previous diffusion state.
    values = []
    for j in range(t - 2, t + 1):
        if j < 0:
            values.append(np.zeros((2, 112, 112), np.float32))
        else:
            values.append(a["z"][j].reshape(2, 2, 56, 112).mean(1).repeat(2, axis=1))
    return np.stack(values, -1)


def prepare(a, t, old, key, kind, history, solver):
    obs, mask = inputs(a, t)
    anchor = a["mean"][t]
    amount = np.zeros_like(anchor)
    init = old
    if kind in ("batch", "windows"):
        init = windows(a, t)
    elif kind == "vivit":
        if len(history) >= 4:
            init = old.copy()
            init[..., 2] = solver.transition(history)
    elif kind not in ("official", "seq4", "seq8", "seq16"):
        low = anchor
        if kind.startswith("particles"):
            low = a["z"][t].reshape(2, 2, 56, 112).mean(1)
        if kind.startswith("prior"):
            low = a["prior"][t].mean(0)
        retain = np.ones_like(anchor)
        if kind in (
            "uniform",
            "confidence",
            "permute",
            "retain",
            "retain_flat",
            "retain_shuffle",
        ):
            sd = a["sd"][t]
            confidence = 1 / (0.02 + sd)
            confidence = confidence / confidence.mean(1, keepdims=True)
            if kind in ("permute", "retain_shuffle"):
                confidence = confidence[
                    :, np.random.default_rng(317 + t).permutation(112)
                ]
            if kind.startswith("retain"):
                retain = np.clip(0.65 * confidence, 0, 1)
                if kind == "retain_flat":
                    retain = np.full_like(retain, retain.mean())
            else:
                amount = UNIFORM * (retain if kind == "uniform" else confidence)
                # No additional clean-target correction on actually measured coordinates.
                amount = amount * (~a["mask"][t, None])
                amount = amount * (UNIFORM * 98 * 56 / max(float(amount.sum()), 1e-8))
        init = blend(old, low, retain, np)
    return obs, mask, init, key, anchor, amount


def schedule(scores, threshold):
    # One high-cost frame per adjacent pair. Never inspect the second score before deciding the first.
    steps = np.full(len(scores), 4, int)
    for i in range(0, len(scores) - 1, 2):
        steps[i + int(scores[i] < threshold)] = 8
    return steps


def project(img, a, idx):
    obs = a["obs"][idx]
    return np.where(obs != 0, obs, img)


def solve(solver, a, cold, kind, steps, paired=False):
    start = perf_counter()
    old = cold["resume_posterior_samples"]
    history = [old[..., 2:3]]
    n = len(a["mask"])
    batch = 3 if kind == "batch" else 1
    if (n - 1) % batch:
        raise ValueError("Need complete batches")
    images = [old[0]]
    times = []
    alternate = []
    separation = []
    keys = a["keys"]
    auxiliary = 0.0
    for t in range(1, n, batch):
        t0 = perf_counter()
        before = sum(solver.compilation.values())
        args = [
            prepare(a, i, old, keys[i - 1], kind, history, solver)
            for i in range(t, t + batch)
        ]
        k = int(steps[t - 1])
        result = solver.run(
            k, args[0] if batch == 1 else tuple(np.stack(v) for v in zip(*args)), batch
        )
        results = result[None] if batch == 1 else result
        times.append(perf_counter() - t0 - (sum(solver.compilation.values()) - before))
        if paired:
            begin = perf_counter()
            alternate.append(solver.run(8, args[0])[0, ..., 2])
            auxiliary += perf_counter() - begin
        for old in results:
            history.append(old[..., 2:3])
            images.append(old[0])
            separation.append(float(np.abs(old[0, ..., -1] - old[1, ..., -1]).mean()))
    info = dict(
        ms=1000 * sum(times) / (n - 1),
        p95_call_ms=1000 * float(np.quantile(times, 0.95)),
        steps=float(np.mean(steps)),
        spread=float(np.mean(separation)),
        wall_s=perf_counter() - start - auxiliary,
        paired_probe_s=auxiliary,
    )
    return np.stack(images), np.array(alternate), info


def loss(image, truth):
    return 10 * np.log10(
        4 / np.maximum(((image.astype(float) - truth[..., 0]) ** 2).mean((1, 2)), 1e-12)
    )


def probe(a, truth, images, alternate):
    s = slice(1, None)
    return loss(project(alternate, a, s), truth[s]) - loss(
        project(images[s, ..., -1], a, s), truth[s]
    )


def fit_value(features, target):
    mean = features.mean(0)
    scale = features.std(0).clip(1e-5)
    z = (features - mean) / scale
    w = np.linalg.solve(
        z.T @ z + 10 * np.eye(z.shape[1]), z.T @ (target - target.mean())
    )
    return dict(
        mean=mean.tolist(),
        scale=scale.tolist(),
        coef=w.tolist(),
        cut=[
            float(np.median(features[:, 0])),
            float(np.median(features[:, 1])),
            float(np.median(z @ w)),
        ],
    )


def rules(a, reg):
    x = a["features"][1:]
    values = ((x - reg["mean"]) / reg["scale"]) @ reg["coef"]
    return {
        k: schedule(y, c)
        for k, y, c in zip(
            DYNAMIC, [np.ones(len(x)), x[:, 0], x[:, 1], values], [0, *reg["cut"]]
        )
    }


def score(images, a, truth, wait=0, fuse=False):
    # t=1..63 for immediate. The cold frame is identical and accounted separately.
    ids = np.arange(1, len(images) - wait)
    img = images[ids + wait, ..., 2 - wait]
    if fuse:
        img = np.mean([images[ids + j, ..., 2 - j] for j in range(wait + 1)], axis=0)
    predicted = project(img, a, ids)
    err = predicted - truth[ids, ..., 0]
    metrics = [
        measurements(
            truth[t],
            p[..., None],
            np.broadcast_to(a["mask"][t, None, :, None], truth[t].shape),
        )
        for t, p in zip(ids, predicted)
    ]
    s = np.array([q["psnr"] for q in metrics])
    return dict(
        wait=wait,
        targets=len(ids),
        lines=float(a["mask"][ids].sum(1).mean()),
        psnr=float(s.mean()),
        late_psnr=float(s[-12:].mean()),
        early_psnr=float(s[:12].mean()),
        ssim=float(np.mean([q["ssim"] for q in metrics])),
        mae=float(np.mean([q["unobserved_mae"] for q in metrics])),
        temporal=float(np.abs(np.diff(err, axis=0)).mean()),
    )


def initialize(solver, a, cold):
    a["keys"] = np.asarray(solver.keys(cold["resume_seed"]))
    if a["keys"].shape != (63, 2):
        raise ValueError("unexpected RNG shape")


def calibration(out, lock, solver, fetch):
    dest = out / "calibration.json"
    if dest.exists():
        return read_json(dest)
    x = []
    y = []
    for name in lock["development"]:
        file = out / "calibration" / (name + ".npz")
        if not committed(file):
            a, cold, truth = fetch(name)
            images, alt, info = solve(solver, a, cold, "mean4", [4] * 63, True)
            commit_array(
                file,
                dict(features=a["features"][1:], target=probe(a, truth, images, alt)),
                case=name,
            )
            print("VALUE_DEV", name, info, flush=True)
        row = archive_arrays(file)
        x.append(row["features"])
        y.append(row["target"])
    fit = fit_value(np.concatenate(x), np.concatenate(y))
    atomic_json(dest, fit)
    return fit


def benchmark(out, lock, n, solver, reg, fetch):
    start = perf_counter()
    a, cold, truth = fetch(n)
    plans = rules(a, reg)
    stats = {}
    stored = {}
    timing = {}
    costs = 0.0
    for tag in [*ARMS, *DYNAMIC]:
        steps = np.full(63, ARMS[tag]) if tag in ARMS else plans[tag]
        if tag == "matched":
            steps[-1] = 4
        result, alt, info = solve(
            solver, a, cold, "mean4" if tag in plans else tag, steps, tag == "mean4"
        )
        t0 = perf_counter()
        if info["spread"] <= 0:
            raise ValueError("Particles collapsed")
        if tag == "mean4":
            delta = probe(a, truth, result, alt)
            stored["local_delta_db"] = delta
            oracle = np.argsort(-delta)[:31]
            timing["offline_best_gain_db"] = float(delta[oracle].sum() / 63)
            for k, plan in plans.items():
                timing[k + "_offline_gain_db"] = float(delta[plan == 8].sum() / 63)
                stored[k + "_steps"] = plan
        if tag == "windows":
            serial = result
        if tag == "batch":
            info["serial_rms"] = float(np.sqrt(np.mean((serial - result) ** 2)))
        stored[tag] = project(result[1:, ..., -1], a, slice(1, None))[[0, 15, 31, 62]]
        stats[tag] = dict(**score(result, a, truth), **info)
        if tag in LATE:
            for wait in (1, 2):
                for fuse in (False, True):
                    label = tag + ("_fusion" if fuse else "_late") + str(wait)
                    stats[label] = dict(**score(result, a, truth, wait, fuse), **info)
        costs += perf_counter() - t0
    for tag, r in stats.items():
        ref = (
            stats["official_late" + str(r["wait"])] if r["wait"] else stats["official"]
        )
        for key in ("psnr", "mae", "temporal", "ssim", "ms"):
            r["delta_" + key] = r[key] - ref[key]
        if tag in plans:
            r["vs_matched_db"] = r["psnr"] - stats["matched"]["psnr"]
            r["vs_alternate_db"] = r["psnr"] - stats["alternate"]["psnr"]
    stats["batch"]["serial_psnr_gap"] = (
        stats["batch"]["psnr"] - stats["windows"]["psnr"]
    )
    for tag, comparison in [
        ("vivit", "seq4"),
        ("confidence", "uniform"),
        ("permute", "uniform"),
        ("confidence", "permute"),
        ("retain", "retain_shuffle"),
        ("retain", "retain_flat"),
        ("batch", "windows"),
        ("uniform", "mean4"),
    ] + [
        (k + str(s), "seq" + str(s))
        for k in ("mean", "particles", "prior")
        for s in (4, 8)
    ]:
        for metric in ("psnr", "mae", "ms", "ssim", "temporal"):
            stats[tag]["vs_" + comparison + "_" + metric] = (
                stats[tag][metric] - stats[comparison][metric]
            )
    stored["mask"] = a["mask"]
    dest = out / "examples" / (n + ".npz")
    commit_array(dest, stored, case=n)
    timing.update(
        scoring_s=costs,
        archived_cold_s=float(cold["seconds"]),
        cold_psnr=float(loss(cold["prediction"][..., 0][None], truth[:1])[0]),
        action_s=float(a["action_s"].sum()),
        forecast_s=float(a["forecast_s"]),
        fm_cache_s=read_json((out / "fm" / (n + ".npz")).with_suffix(".json"))[
            "seconds"
        ],
        peak_bytes=int(
            (solver.jax.devices()[0].memory_stats() or {}).get("peak_bytes", 0)
        ),
    )
    row = dict(
        case=n,
        frames=len(truth),
        metrics=stats,
        timing=timing,
        lock=digest(lock),
        seconds=perf_counter() - start,
        sha=sha256(dest),
        calibration=digest(reg),
    )
    atomic_json(out / "cases" / (n + ".json"), row)
    return row


def main(out, data, checkpoint):
    start = perf_counter()
    lock = read_json(out / "model_run.json")
    teacher, _, c, v = locked(out, data)
    if (
        lock["cases"] != v["cases"][32:96]
        or lock["development"] != v["cases"][:4]
        or {
            f.relative_to(checkpoint).as_posix(): sha256(f)
            for f in checkpoint.rglob("*")
            if f.is_file()
        }
        != c["official"]
    ):
        raise ValueError("CASL checkpoint or cohort changed")
    shutil.copyfile("docs/seu_coupled.md", out / "protocol.md")
    solver = Solver(checkpoint, out.parent / "seqdiff-core-1870393/vivit/best.keras")
    init_s = perf_counter() - start

    def fetch(n):
        a, cold, truth = acquire(out, teacher, v, data, n, lock["p7"])
        initialize(solver, a, cold)
        return a, cold, truth

    reg = calibration(out, lock, solver, fetch)
    rows = []
    for i, n in enumerate(lock["cases"]):
        file = out / "cases" / (n + ".json")
        if file.exists():
            row = read_json(file)
            path = out / "examples" / (n + ".npz")
            if (
                row["lock"] != digest(lock)
                or row["calibration"] != digest(reg)
                or not committed(path)
                or row["sha"] != sha256(path)
            ):
                raise ValueError("Mismatched resume")
        else:
            row = benchmark(out, lock, n, solver, reg, fetch)
            print(
                "COUPLED_CASE",
                i + 1,
                len(lock["cases"]),
                n,
                row["seconds"],
                row["metrics"]["official"]["psnr"],
                flush=True,
            )
        rows.append(row)
        if i == 7 and not (out / "pilot.json").exists():
            pilot = dict(
                cases=8,
                remaining=56,
                load_s=init_s,
                compilation_and_first_calls_s=solver.compilation,
                projected_remaining_h=float(
                    np.mean([r["seconds"] for r in rows[1:]]) * 56 / 3600
                ),
                elapsed_s=perf_counter() - start,
                vivit=VIVIT,
            )
            print("PILOT_INCLUDED", pilot, flush=True)
            atomic_json(out / "pilot.json", pilot)
    print("COUPLED_FINISHED", len(rows), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
