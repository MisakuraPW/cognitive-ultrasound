"""Native official CASL cold start and post-acquisition replay."""
import argparse
import time
from pathlib import Path

import numpy as np

from .acceleration_cohort import FOLDS
from .delayed_casl import CONFIG, project
from .hybrid_contract import (
    BUDGET, METRICS, PILOT_CASES, PILOT_FRAMES, archive, case_file, cohort, official_seed,
    rotation, sample, truth,
)
from .preparation.casl import Adapter
from .preparation.common import atomic_json, atomic_npz, emit, read_json
from .provenance import sha256
from .speedbench import fingerprint, measurements, statistics


class Official:
    def __init__(self, checkpoint):
        self.adapter = Adapter(dict(CONFIG, checkpoint=str(checkpoint)))
        self.jax = self.adapter.jax
        self.jax.config.update("jax_default_matmul_precision", "highest")

    def current(self):
        return np.asarray(self.adapter.state.mask[0, :, -1], dtype=bool)

    def step(self, measured, mask, *, force=False, collect_action=False):
        t0 = time.perf_counter()
        if force:
            self.adapter.force_lines(np.flatnonzero(mask))
        array = self.jax.numpy.asarray(measured)
        raw, following = self.adapter.agent.recover(array, self.adapter.state)
        self.adapter.state = following
        next_mask = np.asarray(following.selected_lines, dtype=bool) if collect_action else None
        action_s = time.perf_counter() - t0 if collect_action else None
        prediction = project(np.asarray(raw), measured, mask, official=True)
        elapsed = time.perf_counter() - t0
        if not np.isfinite(prediction).all():
            raise FloatingPointError("CASL produced a nonfinite reconstruction")
        return prediction, next_mask, action_s, elapsed

    def cold(self, first, seed):
        self.adapter.reset(seed)
        mask = self.current()
        measured = sample(first, mask)
        prediction, next_mask, action_s, elapsed = self.step(measured, mask, collect_action=True)
        arrays = self.adapter.arrays()
        if (arrays["resume_posterior_samples"].shape != (2, 112, 112, 3)
                or not np.isfinite(arrays["resume_posterior_samples"]).all()):
            raise FloatingPointError("Invalid two-particle CASL initialization")
        return dict(**arrays, mask=mask, measurement=measured, prediction=prediction,
                    next_mask=next_mask, seconds=elapsed, official_action_s=action_s,
                    valid=np.array([False, False, True]), seed=seed)


def direct(model, frames, cold):
    model.adapter.restore(cold)
    anchor = cold["next_mask"]
    mask = [cold["mask"]]
    observed = [cold["measurement"]]
    predictions = [cold["prediction"]]
    actions, backend = [], []
    for frame in frames[1:]:
        mask.append(anchor)
        observed.append(sample(frame, anchor))
        prediction, anchor, action_s, elapsed = model.step(observed[-1], mask[-1], collect_action=True)
        predictions.append(prediction)
        actions.append(action_s)
        backend.append(elapsed)
    return dict(mask=np.stack(mask), measurement=np.stack(observed), prediction=np.stack(predictions),
                actions=np.asarray(actions[:-1]), backend=np.asarray(backend))


def replay(model, cold, masks, observed):
    if (masks.shape != (len(observed), 112) or observed.ndim != 4
            or not np.all(masks.sum(1) == BUDGET) or not np.isfinite(observed).all()
            or not np.array_equal(masks[0], cold["mask"])
            or not np.array_equal(observed[0], cold["measurement"])
            or np.any(observed[~np.broadcast_to(masks[:, None, :, None], observed.shape)] != 0)):
        raise ValueError("Replay requires exactly the saved measured columns and common cold start")
    started = time.perf_counter()
    model.adapter.restore(cold)
    reconstructions, times = [cold["prediction"]], []
    for mask, measured in zip(masks[1:], observed[1:]):
        value, _, _, elapsed = model.step(measured, mask, force=True)
        reconstructions.append(value)
        times.append(elapsed)
    images = np.stack(reconstructions)
    return images, np.asarray(times), time.perf_counter() - started


def get_cold(model, first, case, role, root, cfg):
    path = case_file(root / "cold", role, case)
    seed = official_seed(cfg["seed"], case)
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            value = {k: saved[k] for k in saved.files}
        if int(value["seed"]) != seed or not np.array_equal(sample(first, value["mask"]), value["measurement"]):
            raise ValueError("Existing cold record has conflicting observations or seed")
        return value
    value = model.cold(first, seed)
    atomic_npz(path, **value)
    return value


def warm_stats(seconds):
    return statistics(seconds) if len(seconds) else None


def quality(frames, prediction, masks):
    rows = [measurements(target, image, np.broadcast_to(action[None, :, None], target.shape))
            for target, image, action in zip(frames, prediction, masks, strict=True)]
    groups = {}
    for key, measured in (("all", rows), ("handoff_early", rows[1:5]),
                          ("stable", rows[5:] or rows[1:])):
        groups[key] = {metric: float(np.mean([r[metric] for r in measured])) for metric in METRICS}
    return rows, groups


def open_archived(bundle, name, frames, data, mode):
    p = bundle / "official" / mode / Path(name).stem
    receipt = read_json(p / "complete.json")
    source = read_json(bundle / "manifest.json")["files"][name]
    if (receipt["case"] != name or receipt["mode"] != mode or receipt["method"] != "official"
            or receipt["frames"] != len(frames) or source != fingerprint(data / FOLDS["test"] / name)):
        raise ValueError("Historic CASL inputs or evaluation scope do not match")
    filename = p / "reference.npz"
    if sha256(filename) != receipt["artifacts"]["reference.npz"]:
        raise ValueError("Historic CASL predictions were modified")
    with np.load(filename, allow_pickle=False) as z:
        mask, prediction, next_mask = (z[key] for key in ("mask", "prediction", "action"))
    masks = mask[:, 0, :, 0].astype(bool)
    if not np.all(masks.sum(1) == BUDGET) or not np.array_equal(masks[1:], next_mask[:-1].astype(bool)):
        raise ValueError("Expected native CASL trajectory to match its own previous actions")
    _, scores = quality(frames, prediction, masks)
    if any(not np.isclose(scores["all"][k], receipt["quality"][k], atol=1e-7, rtol=0) for k in METRICS):
        raise ValueError("Recomputed official metrics differ from its archived receipt")
    return masks, prediction, scores, receipt


def plot_angles(out, case, arms):
    from PIL import Image, ImageDraw

    height = 112 * 2
    width = 64 * 3
    image = Image.new("RGB", ((width+14)*len(arms)+12, height+45), "white")
    draw = ImageDraw.Draw(image)
    draw.text((12, 4), f"{case}   x: frame | y: scan angle (0 to 111)", fill="black")
    for i, (method, masks) in enumerate(arms.items()):
        x = 12+i*(width+14)
        draw.text((x, 20), method, fill="black")
        pixels = np.where(masks.T, 0, 255).astype(np.uint8)
        angle = Image.fromarray(pixels).resize((len(masks)*3, height), Image.Resampling.NEAREST)
        image.paste(angle, (x, 33))
        draw.rectangle((x, 33, x+len(masks)*3, 33+height), outline="gray")
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)


def start_manifest(out, locked, config, data, checkpoint, bundle, mode):
    expected = read_json(bundle / "identity.json")["assets"]["checkpoint"]
    sources = {p.relative_to(checkpoint).as_posix(): sha256(p)
               for p in checkpoint.rglob("*") if p.is_file()}
    archived = {Path(k).relative_to(config["checkpoint"]).as_posix(): v for k, v in expected.items()}
    if sources != archived:
        raise ValueError("Archived and current native CASL checkpoints differ")
    identity = dict(cohort=locked, archived=str(bundle), mode=mode, seed=config["seed"],
                    data=str(data), checkpoint=sources, cold_steps=500, warm_steps=50,
                    posterior_particles=2, lines=BUDGET, precision="FP32")
    path = out / "manifest.json"
    if path.exists() and read_json(path) != identity:
        raise ValueError("Output belongs to a different experiment")
    atomic_json(path, identity)


def prepare(model, data, output, locked, cfg, bundle, mode):
    # Before the full crop, test equality using an actual cold posterior and real inputs.
    for case in locked["cases"]["development"][:PILOT_CASES]:
        frames = truth(data, "development", case, PILOT_FRAMES)
        cold = get_cold(model, frames[0], case, "development", output, cfg)
        official = direct(model, frames, cold)
        result, _, _ = replay(model, cold, official["mask"], official["measurement"])
        error = float(np.max(np.abs(official["prediction"]-result)))
        if error > 2e-4:
            raise ValueError(f"Paired native trajectory replay mismatch: {error}")
        atomic_json(output / "audit" / f"{case}.json", dict(frames=len(frames), max_abs=error,
                    bitwise_identical=np.array_equal(official["prediction"], result)))
        emit("HYBRID_REPLAY_AUDIT", case=case, frames=len(frames), max_abs=error)
    name = locked["cases"]["test"][0]
    frames = truth(data, "test", name)
    masks, predictions, _, _ = open_archived(bundle, name, frames, data, mode)
    cold = get_cold(model, frames[0], name, "test", output, cfg)
    instrumented = direct(model, frames[:PILOT_FRAMES], cold)
    np.testing.assert_array_equal(instrumented["mask"], masks[:PILOT_FRAMES])
    np.testing.assert_allclose(instrumented["prediction"], predictions[:PILOT_FRAMES],
                               atol=2e-4, rtol=2e-4)
    emit("HYBRID_ARCHIVE_AUDIT", case=name, frames=PILOT_FRAMES)
    for role in ("train", "development"):
        build_cold(model, data, output, locked["cases"][role], role, cfg)


def build_cold(model, data, output, names, role, cfg):
    for i, case in enumerate(names):
        first = truth(data, role, case, 2)[0]
        record = get_cold(model, first, case, role, output, cfg)
        if i < 2 or (i+1) % 32 == 0 or i+1 == len(names):
            emit("HYBRID_COLD", role=role, completed=i+1, total=len(names), seconds=float(record["seconds"]))


def test_case(model, data, output, archive_path, cfg, case, role, index, mode):
    folder = output / "case_results" / role / Path(case).stem
    marker = folder / "complete.json"
    if marker.is_file():
        value = read_json(marker)
        if any(sha256(folder / filename) != checksum for filename, checksum in value["artifacts"].items()):
            raise ValueError("Result artifact checksum differs")
        return value
    started = time.perf_counter()
    frames = truth(data, role, case, 64 if role == "test" else PILOT_FRAMES)
    cold = get_cold(model, frames[0], case, role, output, cfg)
    native_time = None
    if role == "test":
        native_mask, native_image, native_quality, reference = open_archived(
            archive_path, case, frames, data, mode,
        )
        if not np.array_equal(native_mask[0], cold["mask"]):
            raise ValueError("Native and current cold-start sampling differs")
        np.testing.assert_allclose(native_image[0], cold["prediction"], atol=2e-4, rtol=2e-4)
        if index < 4:
            instrumentation = direct(model, frames, cold)
            if not np.array_equal(instrumentation["mask"], native_mask):
                raise ValueError("Native same-card timing produced a different action trajectory")
            np.testing.assert_allclose(instrumentation["prediction"], native_image, atol=2e-4, rtol=2e-4)
            native_time = instrumentation["actions"]
    else:
        instrumentation = direct(model, frames, cold)
        native_mask, native_image = instrumentation["mask"], instrumentation["prediction"]
        _, native_quality = quality(frames, native_image, native_mask)
        reference = None
    with np.load(case_file(output / "acquired", role, case), allow_pickle=False) as src:
        acquired = {k: src[k] for k in src.files}
    if int(acquired["casl_seed"]) != int(cold["seed"]):
        raise ValueError("Replay has a different CASL cold seed")
    rotating = np.stack([rotation(cold["mask"], i) for i in range(len(frames))])
    hybrid_mask = acquired["mask"]
    if not np.array_equal(acquired["measurement"], np.where(
        hybrid_mask[:, None, :, None], frames, 0
    )):
        raise ValueError("Hybrid replay measurements are not the actual sensor samples")
    hybrid, hybrid_time, hybrid_wall = replay(model, cold, hybrid_mask, acquired["measurement"])
    rotated, rotate_time, rotate_wall = replay(
        model, cold, rotating, np.stack([sample(frame, m) for frame, m in zip(frames, rotating)]),
    )
    hybrid_rows, hybrid_quality = quality(frames, hybrid, hybrid_mask)
    rotate_rows, rotate_quality = quality(frames, rotated, rotating)
    atomic_npz(folder / "outputs.npz", hybrid=hybrid, rotate=rotated, native=native_image,
               mask_hybrid=hybrid_mask, mask_rotate=rotating, mask_native=native_mask,
               hybrid_reconstruction_s=hybrid_time, rotate_reconstruction_s=rotate_time,
               native_action_s=native_time if native_time is not None else np.empty(0))
    atomic_json(folder / "frames.json", dict(hybrid=hybrid_rows, rotate=rotate_rows))
    if index < 6:
        plot_angles(folder / "scan_lines.png", case,
                    {"Official CASL": native_mask, "Hybrid": hybrid_mask, "Rotation": rotating})
    timings = dict(cold_s=float(cold["seconds"]), cold_native_action_s=float(cold["official_action_s"]),
                   handoff_s=float(acquired["handoff_s"]), hybrid_action=warm_stats(acquired["action_seconds"]),
                   hybrid_acquisition_total_s=float(cold["seconds"]+acquired["handoff_s"]+
                            acquired["action_seconds"].sum()+acquired["last_update_s"]),
                   hybrid_reconstruction_s=hybrid_wall, rotate_reconstruction_s=rotate_wall,
                   joint_wall_s=time.perf_counter()-started,
                   archived_native_sequence_s=reference["case_wall_excluding_micro_s"] if reference else None)
    result = dict(case=case, frames=len(frames), quality=dict(official=native_quality, hybrid=hybrid_quality,
                  rotate=rotate_quality), timing=timings, arts_source=str(archive_path) if reference else None,
                  artifacts={p.name:sha256(p) for p in folder.iterdir() if p.is_file()})
    atomic_json(marker, result)
    return result


def report(output, rows):
    arms = ("official", "hybrid", "rotate")
    qualities = {a:{s:{m:float(np.mean([r["quality"][a][s][m] for r in rows])) for m in METRICS}
                     for s in ("all", "handoff_early", "stable")} for a in arms}
    paired = {}
    for first, second in (("hybrid", "official"), ("hybrid", "rotate"), ("rotate", "official")):
        differences = np.array([[r["quality"][first]["all"][m] - r["quality"][second]["all"][m]
                                  for m in METRICS] for r in rows])
        estimates = differences[np.random.default_rng(407).integers(len(rows), size=(2000,len(rows)))].mean(1)
        paired[f"{first}_minus_{second}"] = {
            m:dict(mean=float(differences[:,i].mean()), ci95=np.quantile(estimates[:,i],[.025,.975]).tolist())
            for i,m in enumerate(METRICS)
        }
    paired_action, official_times, hybrid_times = [], [], []
    for row in rows:
        p = output / "case_results/test" / Path(row["case"]).stem / "outputs.npz"
        with np.load(p, allow_pickle=False) as z:
            native = z["native_action_s"]
        with np.load(case_file(output / "acquired", "test", row["case"]), allow_pickle=False) as z:
            times = z["action_seconds"]
        hybrid_times.extend(times[4:])
        if len(native):
            official_times.extend(native[4:])
            paired_action.extend(times[4:])
    duration = {key:float(np.mean([r["timing"][key] for r in rows])) for key in (
        "cold_s", "handoff_s", "hybrid_acquisition_total_s", "hybrid_reconstruction_s",
        "rotate_reconstruction_s", "archived_native_sequence_s", "joint_wall_s")}
    duration["hybrid_acquire_then_reconstruct_s"] = (
        duration["hybrid_acquisition_total_s"] + duration["hybrid_reconstruction_s"]
    )
    value = dict(cases=len(rows), frames=sum(r["frames"] for r in rows), lines=BUDGET,
                 quality=qualities, paired=paired, mean_case_s=duration,
                 stable_action_s=dict(hybrid_all=statistics(hybrid_times),
                                      hybrid_paired=statistics(paired_action), official_paired=statistics(official_times)))
    atomic_json(output / "summary.json", value)
    atomic_json(output / "complete.json", dict(summary_sha256=sha256(output / "summary.json"), cases=len(rows)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "verify-pilot", "report"))
    for key in ("data", "jobs", "checkpoint", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    locked = cohort()
    bundle, cfg = archive(a.jobs, locked)
    mode = next(m for m in cfg["modes"] if m != "fixed")
    start_manifest(a.output, locked, cfg, a.data, a.checkpoint, bundle, mode)
    model = Official(a.checkpoint)
    if a.stage == "prepare":
        prepare(model, a.data, a.output, locked, cfg, bundle, mode)
    elif a.stage == "verify-pilot":
        names = locked["cases"]["development"][:PILOT_CASES]
        for i, name in enumerate(names):
            value = test_case(model, a.data, a.output, bundle, cfg, name, "development", i, mode)
            emit("HYBRID_PILOT_PASSED", case=name, frames=value["frames"], timing=value["timing"])
        build_cold(model, a.data, a.output, locked["cases"]["test"], "test", cfg)
    else:
        names = locked["cases"]["test"]
        rows = []
        for i, name in enumerate(names):
            rows.append(test_case(model, a.data, a.output, bundle, cfg, name, "test", i, mode))
            if i < 2 or (i+1) % 8 == 0 or i+1 == len(names):
                emit("HYBRID_FINAL_CASE", case=name, completed=i+1, total=len(names), frames=rows[-1]["frames"])
        if sum(r["frames"] for r in rows) != 8136:
            raise ValueError("Expected all 8,136 common test frames")
        report(a.output, rows)
        emit("HYBRID_COMPLETE", path=str(a.output))


if __name__ == "__main__":
    main()
