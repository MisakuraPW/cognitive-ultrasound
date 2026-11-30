"""Frozen CASL temporal readout and observation-matched three-slot ablation."""

import argparse
import csv
import inspect
import time
from pathlib import Path

import h5py
import numpy as np

from .config import CASL_COMMIT, ROOT, ZEA_COMMIT
from .data import read_splits
from .experiments import case_seed
from .preparation.common import atomic_json, digest, emit, read_frames, read_json
from .preparation.suite import run_lock
from .provenance import sha256
from .speedbench import fingerprint, measurements

CONFIG = dict(seed=42, budget=14, particles=2, precision="float32", frames=64,
              cold_steps=500, warm_steps=50, pilot_cases=16, targets_per_case=4)
CONTEXTS = {"A": (False, True, False), "B": (True, True, False),
            "C": (False, True, True), "D": (True, True, True)}
METRICS = ("unobserved_mae", "psnr", "ssim")
PAIRS = (("late1", "original"), ("late2", "original"), ("late2", "late1"),
         ("A", "original"), ("B", "original"), ("C", "original"), ("D", "original"),
         ("E", "original"), ("B", "A"), ("C", "A"), ("D", "A"),
         ("D", "B"), ("D", "C"), ("E", "D"))


def target_indices(count):
    # Keep two frames on each side for E and paired online readouts.
    if count < 8:
        raise ValueError(f"Too short for four interior targets: {count}")
    indices = np.linspace(2, count - 3, CONFIG["targets_per_case"]).round().astype(int)
    if len(set(indices)) != CONFIG["targets_per_case"]:
        raise ValueError(f"Too short for four interior targets: {count}")
    return indices.tolist()


def window(observations, masks, indices, enabled):
    acquired = np.moveaxis(masks[indices, :], 0, -1)
    mask = acquired[None, :, :] & np.asarray(enabled)[None, None, :]
    values = np.moveaxis(observations[indices, ..., 0], 0, -1)
    mask = np.broadcast_to(mask, values.shape)
    return np.ascontiguousarray(np.where(mask, values, 0), dtype=np.float32), mask.astype(np.float32)


def project(raw, observed, mask, *, official):
    observed_locations = observed != 0 if official else mask[None, :, None]
    return np.where(observed_locations, observed, raw)


class Casl:
    def __init__(self, checkpoint):
        from .preparation.casl import Adapter

        self.adapter = Adapter(dict(CONFIG, checkpoint=checkpoint))
        self.jax = self.adapter.jax
        self.jax.config.update("jax_default_matmul_precision", "highest")
        from ulsa.entropy import pixelwise_entropy

        self.entropy = self.jax.jit(lambda p: pixelwise_entropy(p[None, ..., 0], 1.0)[0])
        # Use the same sampler closure and upstream model as the official agent.
        # Only the measurement window, mask and explicitly supplied warm state vary.
        upstream = inspect.unwrap(self.adapter.agent.recover).keywords
        self.sample = self.jax.jit(upstream["posterior_sample"])

    def reset(self, seed):
        self.adapter.reset(seed)

    def observe(self, frame):
        tick = time.perf_counter()
        jax, jnp = self.jax, self.jax.numpy
        state = self.adapter.state
        mask = np.asarray(state.mask[0, :, -1], dtype=bool)
        if int(mask.sum()) != CONFIG["budget"]:
            raise ValueError(f"Expected 14 distinct CASL scan lines, got {mask.sum()}")
        measured = np.where(mask[None, :, None], frame, 0)
        data = jax.block_until_ready(jnp.asarray(measured))
        start = time.perf_counter()
        _, following = self.adapter.agent.recover(data, state)
        jax.block_until_ready(following)
        core = time.perf_counter() - start
        uncertainty = self.entropy(following.belief_distribution)
        posterior, selected, uncertainty = map(
            np.asarray, (following.posterior_samples, following.selected_lines, uncertainty)
        )
        self.adapter.state = following
        if posterior.shape != (2, 112, 112, 3) or not (
            np.isfinite(posterior).all() and np.isfinite(uncertainty).all()
        ):
            raise FloatingPointError("Invalid online posterior or uncertainty")
        return mask, measured, posterior, selected, uncertainty, core, time.perf_counter() - tick

    def posterior(self, observation, mask, key, initial=None):
        jnp = self.jax.numpy
        data, operator = self.jax.block_until_ready((jnp.asarray(observation), jnp.asarray(mask)))
        start = time.perf_counter()
        result = self.jax.block_until_ready(self.sample(data, operator, initial, key))
        elapsed = time.perf_counter() - start
        if not np.isfinite(np.asarray(result)).all():
            raise FloatingPointError("Invalid controlled posterior")
        return result, elapsed


def score(target, prediction, mask, arm, index, waiting, seconds, availability):
    mask_image = np.broadcast_to(mask[None, :, None], target.shape)
    value = measurements(target, prediction, mask_image)
    return dict(arm=arm, frame=index, available_at=availability, wait_frames=waiting,
                compute_s=seconds, **value)


def online(model, truth, seed):
    n = len(truth)
    model.reset(seed)
    masks = np.empty((n, 112), dtype=bool)
    observed = np.empty_like(truth)
    posteriors = np.empty((n, 2, 112, 112, 3), dtype=np.float32)
    readouts = np.zeros((3, *truth.shape), dtype=np.float32)
    valid = np.arange(n)[None, :] + np.arange(3)[:, None] < n
    uncertainty = np.empty(truth.shape[:-1], dtype=np.float32)
    next_lines = np.empty_like(masks)
    times = np.empty((n, 2), dtype=np.float64)
    readout_times = np.zeros((3, n), dtype=np.float64)
    for frame in range(n):
        (masks[frame], observed[frame], posteriors[frame], next_lines[frame],
         uncertainty[frame], *timing) = model.observe(truth[frame])
        times[frame] = timing
        if frame > 0 and not np.array_equal(masks[frame], next_lines[frame - 1]):
            raise ValueError("Acquired lines differ from the previous CASL action")
        for delay in range(min(2, frame) + 1):
            target = frame - delay
            raw = posteriors[frame, 0, ..., 2 - delay : 3 - delay]
            started = time.perf_counter()
            readouts[delay, target] = project(raw, observed[target], masks[target], official=True)
            readout_times[delay, target] = time.perf_counter() - started
    rows = []
    for delay, arm in enumerate(("original", "late1", "late2")):
        for t in np.flatnonzero(valid[delay]):
            seconds = readout_times[delay, t] + (times[t, 0] if delay == 0 else 0.0)
            rows.append(score(truth[t], readouts[delay, t], masks[t], arm, int(t), delay,
                              float(seconds), int(t + delay)))
    return dict(mask=masks, observation=observed, posterior=posteriors, selected_next=next_lines,
                uncertainty=uncertainty, readouts=readouts, readout_valid=valid,
                timing=times, readout_timing=readout_times), rows


def controlled(model, truth, trajectory, targets, seed):
    masks, observations = trajectory["mask"], trajectory["observation"]
    rng = model.jax.random
    base = rng.fold_in(rng.PRNGKey(seed), 0xD31A)
    images = np.empty((len(targets), 5, *truth.shape[1:]), dtype=np.float32)
    prep_s = []
    rows = []
    for i, t in enumerate(targets):
        key = rng.fold_in(base, t)
        centered = np.array([t - 1, t, t + 1])
        for j, (arm, active) in enumerate(CONTEXTS.items()):
            y, m = window(observations, masks, centered, active)
            posterior, elapsed = model.posterior(y, m, key)
            reconstruction = project(np.asarray(posterior[0, ..., 1:2]), observations[t],
                                     masks[t], official=False)
            images[i, j] = reconstruction
            rows.append(score(truth[t], reconstruction, masks[t], arm, t,
                              int(active[-1]), elapsed, t + int(active[-1])))
        first_y, first_m = window(observations, masks, np.array([t - 2, t - 1, t]), CONTEXTS["D"])
        first, seconds = model.posterior(first_y, first_m, rng.fold_in(key, 1))
        # Official CASL forwards the previous three-channel latent in the same slot order.
        last_y, last_m = window(observations, masks, centered, CONTEXTS["D"])
        last, warm_seconds = model.posterior(last_y, last_m, key, initial=first)
        reconstruction = project(np.asarray(last[0, ..., 1:2]), observations[t], masks[t], official=False)
        images[i, 4] = reconstruction
        prep_s.append((seconds, warm_seconds))
        rows.append(score(truth[t], reconstruction, masks[t], "E", t, 1, seconds + warm_seconds, t + 1))
    return dict(frames=np.asarray(targets), reconstructions=images, e_window_s=np.asarray(prep_s)), rows


def save_h5(path, arrays, ablations):
    temp = path.with_suffix(".tmp")
    with h5py.File(temp, "w") as data:
        for prefix, group in (("online", arrays), ("controlled", ablations)):
            target = data.create_group(prefix)
            for name, value in group.items():
                target.create_dataset(name, data=value, compression="lzf")
    temp.replace(path)


def emit_sample(path, truth, trajectory, ablations):
    from PIL import Image, ImageDraw

    i = len(ablations["frames"]) // 2
    t = ablations["frames"][i]
    panels = [truth[t], trajectory["observation"][t], *trajectory["readouts"][:, t],
              *ablations["reconstructions"][i]]
    labels = ["Reference", "Measured", "Original", "Online +1", "Online +2", *"ABCDE"]
    canvas = Image.new("RGB", (5 * 124, 2 * 143), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (label, panel) in enumerate(zip(labels, panels)):
        xy = ((i % 5) * 124 + 6, (i // 5) * 143 + 18)
        image = Image.fromarray(np.round(np.clip((panel[..., 0] + 1) * 127.5, 0, 255)).astype("uint8"))
        draw.text((xy[0], xy[1] - 15), label, fill="black")
        canvas.paste(image, xy)
    canvas.save(path)


def summarize(output, results, wall_s):
    cases, paired = [], []
    for result in results:
        by_arm = {}
        for row in result["rows"]:
            by_arm.setdefault(row["arm"], {})[row["frame"]] = row
        for arm, frames in by_arm.items():
            values = list(frames.values())
            cases.append(dict(case=result["case"], arm=arm, frames=len(frames),
                              wait_frames=values[0]["wait_frames"],
                              compute_s=float(np.mean([r["compute_s"] for r in values])),
                              **{k: float(np.mean([r[k] for r in values])) for k in METRICS}))
        for arm, reference in PAIRS:
            a, b = by_arm[arm], by_arm[reference]
            common = sorted(a.keys() & b.keys())
            paired.append(dict(case=result["case"], contrast=f"{arm}-{reference}", frames=len(common),
                               **{k: float(np.mean([a[t][k] - b[t][k] for t in common])) for k in METRICS}))
    for name, rows in (("cases", cases), ("paired_cases", paired)):
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    def mean_groups(rows, label, keys):
        return {name: {k: float(np.mean([r[k] for r in rows if r[label] == name])) for k in keys}
                for name in dict.fromkeys(r[label] for r in rows)}
    atomic_json(output / "summary.json", dict(
        cases=len(results), aggregation="frames matched within each case then cases equally weighted",
        arms=mean_groups(cases, "arm", (*METRICS, "compute_s", "wait_frames")),
        paired_deltas=mean_groups(paired, "contrast", METRICS), invocation_wall_before_report_s=wall_s,
        case_wall_sum_s=sum(r["wall_s"] for r in results),
        notes=["Online +1/+2 reuse the actual trajectory and add no DPS; the ready frame still requires its own online solve.",
               "E-D changes the inference path as well as accessible history; it is not a pure t-2 effect.",
               "A-D use paired cold starts. E uses an independent cold first window and a paired warm second window."],
    ))


def run(data, checkpoint, output):
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        split = ROOT / "configs/splits/split.yaml"
        names = sorted(read_splits(split)["val"], key=lambda n: case_seed(CONFIG["seed"], n))
        if len(names) != 500 or len(set(names)) != len(names):
            raise ValueError("Expected all 500 distinct official validation cases")
        fingerprints = {}
        for name in names:
            path = data / "val" / name
            with h5py.File(path) as h5:
                frames = min(CONFIG["frames"], len(h5["data/image"]))
            fingerprints[name] = dict(file=fingerprint(path), frames=frames, targets=target_indices(frames))
        manifest = dict(protocol=CONFIG, upstream=dict(casl=CASL_COMMIT, zea=ZEA_COMMIT),
                        source_sha256=sha256(__file__), split_sha256=sha256(split),
                        split="val", test_used=False, ordered_cases=names, cases=fingerprints,
                        checkpoint={str(p.relative_to(checkpoint)): sha256(p)
                                    for p in sorted(checkpoint.rglob("*")) if p.is_file()})
        manifest_file = output / "manifest.json"
        if manifest_file.exists() and read_json(manifest_file) != manifest:
            raise ValueError("Existing output has different configuration, assets or data")
        atomic_json(manifest_file, manifest)
        identity = digest(manifest)
        model = None
        results = []
        for i, name in enumerate(names):
            folder = output / "cases" / Path(name).stem
            folder.mkdir(parents=True, exist_ok=True)
            marker, artifact = folder / "complete.json", folder / "trajectory.h5"
            if marker.exists():
                result = read_json(marker)
                if result["identity"] != identity or sha256(artifact) != result["artifact_sha256"]:
                    raise ValueError(f"Completed artifact changed: {name}")
            else:
                begun = time.perf_counter()
                if model is None:
                    model = Casl(str(checkpoint))
                    emit("model", device=str(model.jax.devices()[0]))
                item = fingerprints[name]
                truth = read_frames(dict(data_root=data), "val", name, item["frames"])
                seed = case_seed(CONFIG["seed"], name)
                trajectory, rows = online(model, truth, seed)
                ablations, other = controlled(model, truth, trajectory, item["targets"], seed)
                save_h5(artifact, trajectory, ablations)
                if i < 3:
                    emit_sample(folder / "example.png", truth, trajectory, ablations)
                result = dict(case=name, seed=seed, identity=identity, artifact_sha256=sha256(artifact),
                              rows=rows + other, wall_s=time.perf_counter() - begun)
                atomic_json(marker, result)
                emit("case", case=name, index=i + 1, total=len(names), wall_s=result["wall_s"])
            results.append(result)
            if i + 1 == CONFIG["pilot_cases"]:
                steady = float(np.mean([r["wall_s"] for r in results[1:]]))
                atomic_json(output / "pilot.json", dict(cases=16, mean_steady_case_s=steady,
                                                       projected_total_hours=steady * len(names) / 3600))
                emit("DELAY_PILOT_OK", cases=16, projected_hours=steady * len(names) / 3600)
        summarize(output, results, time.perf_counter() - start)
        emit("DELAY_RECONSTRUCTION_OK", cases=len(results), output=str(output),
             invocation_wall_s=time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser()
    for name in ("data", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    run(args.data.resolve(), args.checkpoint.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
