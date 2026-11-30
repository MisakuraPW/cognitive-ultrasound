"""Compare frozen flow matching with cached official diffusion trajectories only."""

import argparse
import csv
import ctypes
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

import h5py
import numpy as np

from .config import CASL_COMMIT, ROOT, ZEA_COMMIT
from .data import read_splits
from .delayed_casl import CONFIG as DIFFUSION_PROTOCOL
from .experiments import case_seed
from .flow_posterior import BUDGET, COLD_STEPS, OMEGA, PARTICLES, FlowPosterior, trajectory, warm_schedule
from .preparation.common import atomic_json, digest, emit, read_frames, read_json
from .preparation.suite import run_lock
from .provenance import sha256
from .speedbench import fingerprint, hardware, measurements

BASELINE_REV = "e050d450cf772c14ce84f13aaf37f52f00b1a904"
BASELINE_MANIFEST_SHA = "56469ac24bd8cb31c24ecb1793ff203f1e54328309ad312d110c3e6a7309d30d"
PRESET_REV = "60c13f34bb07477f01a38094ee71c6249b908a40"
ZEA_REV = "9f32e4ae476c8e15ebfbfdfc69e20b85c8d6d192"
PRESET_FILES = {
    "config.json": "fcd406607262be5791531c5bba7c7d5fb13360405d854e458466dbe8cfcde846",
    "model.weights.h5": "1bf5cbaf5d41da61c41e9ac547e7731da4a00d1318cd22deb39e85450e1b0d86",
}
PILOT = 8
OWN_COUNT = 16
FALLBACK_COUNT = 64
METRICS = ("psnr", "ssim", "unobserved_mae")


def validate_baseline(directory, official_config):
    baseline_path = directory / "manifest.json"
    revision = (directory / "revision.txt").read_text(encoding="utf-8").strip()
    if revision != BASELINE_REV or sha256(baseline_path) != BASELINE_MANIFEST_SHA:
        raise ValueError("Expected the verified immutable official validation job 1885012")
    baseline = read_json(baseline_path)
    split_path = ROOT / "configs/splits/split.yaml"
    names = baseline["ordered_cases"]
    expected = sorted(read_splits(split_path)["val"], key=lambda n: case_seed(42, n))
    if (baseline["protocol"] != DIFFUSION_PROTOCOL or baseline["split"] != "val" or
            baseline["test_used"] or len(names) != 500 or names != expected or
            baseline["upstream"] != {"casl": CASL_COMMIT, "zea": ZEA_COMMIT} or
            sha256(split_path) != baseline["split_sha256"] or
            sha256(official_config) != baseline["checkpoint"]["config.json"]):
        raise ValueError("Reference protocol, split, official model or case order does not match")
    return baseline


def load_case(data, baseline_dir, baseline, identity, name):
    file = data / "val" / name
    item = baseline["cases"][name]
    if fingerprint(file) != item["file"]:
        raise ValueError(f"Input fingerprint changed: {name}")
    truth = read_frames(dict(data_root=data), "val", name, item["frames"])
    folder = baseline_dir / "cases" / Path(name).stem
    record = read_json(folder / "complete.json")
    if (record["case"] != name or record["identity"] != identity or
            record["seed"] != case_seed(42, name) or
            sha256(folder / "trajectory.h5") != record["artifact_sha256"]):
        raise ValueError(f"Unverified archived diffusion trajectory: {name}")
    with h5py.File(folder / "trajectory.h5") as handle:
        archived = handle["online"]
        masks, actions = archived["mask"][:], archived["selected_next"][:]
        values, readouts = archived["observation"][:], archived["readouts"][:]
        valid, timing = archived["readout_valid"][:], archived["timing"][:]
        readout_timing = archived["readout_timing"][:]
    validate_observations(truth, masks, values, actions, valid)
    if (readouts.shape != (3, *truth.shape) or not np.isfinite(readouts).all() or
            timing.shape != (len(truth), 2) or not np.isfinite(timing).all() or
            (timing <= 0).any() or readout_timing.shape != valid.shape or
            not np.isfinite(readout_timing).all()):
        raise ValueError(f"Invalid archived readouts or timings: {name}")
    return truth, masks, values, readouts, timing, readout_timing, record


def validate_observations(truth, masks, values, actions, valid):
    frames = len(truth)
    if (masks.shape != (frames, 112) or masks.dtype != bool or
            not np.all(masks.sum(axis=-1) == BUDGET) or not np.array_equal(masks[1:], actions[:-1]) or
            not np.array_equal(values, np.where(masks[:, None, :, None], truth, 0)) or
            not np.array_equal(valid, np.arange(frames)[None, :] + np.arange(3)[:, None] < frames)):
        raise ValueError("Archived mask, action, measured values or valid target frames differ")


def paired_frames(truth, masks, flow, flow_masks, reference, values, reference_record):
    rows = []
    old_rows = {(r["arm"], r["frame"]): r for r in reference_record["rows"]}
    common_changed = 0
    for delay, arm in enumerate(("original", "late1", "late2")):
        for frame in range(len(truth) - delay):
            observation_mask = np.broadcast_to(masks[frame][None, :, None], truth[frame].shape)
            model_mask = np.broadcast_to(flow_masks[frame][None, :, None], truth[frame].shape)
            raw = reference[delay, frame]
            ref = np.where(observation_mask, values[frame], raw)
            common_changed += int(np.count_nonzero(ref != raw))
            metric_values = {
                "diffusion_common_projection": measurements(truth[frame], ref, observation_mask),
                "diffusion_saved": old_rows[arm, frame],
                "flow": measurements(truth[frame], flow[delay, frame], model_mask),
            }
            rows.append(dict(
                frame=frame, wait_frames=delay, target_available_at=frame + delay,
                **{stage: {metric: float(results[metric]) for metric in METRICS}
                   for stage, results in metric_values.items()},
            ))
    return rows, common_changed


def case_timing(values, cold_compiled):
    return {
        "first_core_s": float(values[0, 0]), "first_path_s": float(values[0, 1]),
        "warm_mean_core_s": float(np.mean(values[1:, 0])),
        "warm_mean_path_s": float(np.mean(values[1:, 1])),
        "warm_p50_core_s": float(np.quantile(values[1:, 0], .5)),
        "warm_p95_core_s": float(np.quantile(values[1:, 0], .95)),
        "all_path_s": float(values[:, 1].sum()), "first_in_process": cold_compiled,
    }


def until_ready(frame_path, delay):
    """Accumulated synchronous frame-path time through this readout's ready frame."""
    prefix = np.concatenate(([0.0], np.cumsum(frame_path)))
    lookahead = delay + 1
    return prefix[lookahead:] - prefix[:-lookahead]


def save_example(path, truth, reference, results, observed):
    from PIL import Image, ImageDraw

    t = len(truth) // 2
    images = [truth[t], observed[t], *reference[:, t], *results[:, t]]
    labels = ["Reference", "Flow observed", "DPS now", "DPS +1", "DPS +2", "Flow now", "Flow +1", "Flow +2"]
    canvas = Image.new("RGB", (496, 276), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (value, label) in enumerate(zip(images, labels, strict=True)):
        x, y = (i % 4) * 124 + 6, (i // 4) * 138 + 18
        display = np.round(np.clip((value[..., 0] + 1) * 127.5, 0, 255)).astype(np.uint8)
        canvas.paste(Image.fromarray(display), (x, y))
        draw.text((x, y - 14), label, fill="black")
    canvas.save(path)


def run_case(model, mode, truth, masks, values, reference, times, readout_timing,
             record, timed_first, folder, example, trace):
    own = mode == "own"
    def progress(frame, seconds, spread):
        emit("frame_check", case=record["case"], mode=mode, frames_done=frame,
             sample_s=seconds, particle_mae=spread)
    start = time.perf_counter()
    flow, actual, measured, flow_times, spread = trajectory(
        model, mode, record["seed"], masks, values, truth=truth if own else None,
        progress=progress if trace else None,
    )
    elapsed = time.perf_counter() - start
    if not np.array_equal(measured, np.where(actual[:, None, :, None], truth, 0)):
        raise ValueError("Flow measurements do not equal the acquired original-grid values")
    if not own and (not np.array_equal(actual, masks) or not np.array_equal(measured, values)):
        raise ValueError("Replay diverged from archived diffusion observations")
    rows, changed = paired_frames(truth, masks, flow, actual, reference, values, record)
    if example:
        save_example(folder / f"{mode}.png", truth, reference, flow, measured)
    return dict(
        mode=mode, rows=rows, matched_frames=len(truth), flow_run_s=elapsed,
        line_count=actual.sum(-1), lines_overlap=(actual & masks).sum(-1),
        flow_lines=[np.flatnonzero(x).tolist() for x in actual],
        diffusion_zero_projection_pixels=changed,
        particle_mae=spread, flow_timing=flow_times, diffusion_timing=times,
        diffusion_late_incremental_s=readout_timing,
        timing={
            "flow": case_timing(flow_times[:, [1, 2]], timed_first),
            "diffusion_cached": case_timing(times, record["case"] == timed_first["reference"]),
        },
    )


def describe(values, minimize=False):
    values = np.asarray(values, dtype=np.float64)
    avg = float(values.mean())
    margin = float(1.96 * values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None
    return dict(mean=avg, ci95=[avg - margin, avg + margin] if margin is not None else None,
                improved_cases=int(np.count_nonzero(values < 0 if minimize else values > 0)),
                cases=len(values))


def case_groups(results):
    reports, csv_rows = {}, []
    for mode in ("fixed", "own"):
        selected = [r for r in results if mode in r["arms"]]
        if not selected:
            continue
        per_delay = {}
        for delay in range(3):
            per_case, interactions, total = [], [], 0
            for case in selected:
                arm = case["arms"][mode]
                rows = [r for r in arm["rows"] if r["wait_frames"] == delay]
                now = [r for r in arm["rows"] if r["wait_frames"] == 0][:len(rows)]
                total += len(rows)
                record = {"case": case["case"], "mode": mode, "wait_frames": delay, "frames": len(rows)}
                differences = {}
                for metric in METRICS:
                    def mean(stage, source=rows):
                        return float(np.mean([r[stage][metric] for r in source]))
                    flow = mean("flow")
                    diffusion = mean("diffusion_common_projection")
                    record.update({
                        f"flow_{metric}": flow,
                        f"diffusion_{metric}": diffusion,
                        f"diffusion_saved_{metric}": mean("diffusion_saved"),
                        f"delta_{metric}": flow - diffusion,
                        f"flow_gain_{metric}": flow - mean("flow", now),
                        f"diffusion_gain_{metric}": diffusion - mean("diffusion_common_projection", now),
                    })
                    differences[metric] = record[f"flow_gain_{metric}"] - record[f"diffusion_gain_{metric}"]
                csv_rows.append(record)
                per_case.append(record)
                interactions.append(differences)
            per_delay[delay] = dict(
                frames=total,
                quality={prefix: {key: float(np.mean([r[f"{prefix}_{key}"] for r in per_case]))
                                  for key in METRICS}
                         for prefix in ("flow", "diffusion", "diffusion_saved")},
                flow_minus_diffusion={key: describe([r[f"delta_{key}"] for r in per_case],
                                                    key == "unobserved_mae") for key in METRICS},
                improvement_over_immediate={
                    stage: {key: describe([r[f"{stage}_gain_{key}"] for r in per_case],
                                          key == "unobserved_mae") for key in METRICS}
                    for stage in ("flow", "diffusion")
                },
                gain_difference={key: describe([r[key] for r in interactions], key == "unobserved_mae")
                                 for key in METRICS},
            )
        arms = [r["arms"][mode] for r in selected]
        timing = {}
        # Both models use the same cases. Omit any FM invocation's first
        # compiled path and the original diffusion invocation's first case.
        steady = [r for r in arms if not (r["timing"]["flow"]["first_in_process"][mode] or
                  r["timing"]["diffusion_cached"]["first_in_process"])]
        for engine in ("flow", "diffusion_cached"):
            times = [r["timing"][engine] for r in steady]
            if times:
                summary = {key: float(np.mean([t[key] for t in times]))
                           for key in times[0] if key != "first_in_process"}
                summary.update(steady_cases=len(times), warm_core_fps=1 / summary["warm_mean_core_s"],
                               warm_path_fps=1 / summary["warm_mean_path_s"])
                timing[engine] = summary
        if steady:
            for delay in range(3):
                per_delay[delay]["synchronous_compute_from_target_to_ready_s"] = {
                    label: float(np.mean([
                        until_ready(np.asarray(r[key])[1:, idx], delay).mean() for r in steady
                    ]))
                    for label, key, idx in (
                        ("flow", "flow_timing", 2), ("diffusion_cached", "diffusion_timing", 1),
                    )
                }
        reports[mode] = dict(
            cases=len(selected), by_wait_frames=per_delay, timing=timing,
            actual_line_counts=sorted({n for r in arms for n in r["line_count"]}),
            archived_line_count=BUDGET,
            mean_overlap=float(np.mean([np.mean(r["lines_overlap"]) for r in arms])),
            diffusion_zero_projection_pixels=sum(r["diffusion_zero_projection_pixels"] for r in arms),
            flow_incremental_all_readouts_mean_s=float(np.mean(
                [np.asarray(r["flow_timing"])[:, 3].mean() for r in arms])),
            diffusion_incremental_per_readout_s={
                d: float(np.mean([np.asarray(r["diffusion_late_incremental_s"])[d, :r["matched_frames"]-d].mean()
                                  for r in arms])) for d in (1, 2)
            },
        )
    return reports, csv_rows


def write_report(output, results, runtime):
    reports, rows = case_groups(results)
    temp = output / "paired_cases.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(output / "paired_cases.csv")
    atomic_json(output / "summary.json", dict(
        reference_job=1885012, stages=reports, invocation_runtime_s=runtime,
        resource_comparability="Archived original provided frame timing and same GPU model; historical peak memory unavailable.",
        timing_scope="Flow core includes pooling and own-mode selector. Archived diffusion core includes its selector. "
                     "Path scopes cover acquisition input through synchronized CPU outputs; archived path also computed entropy. "
                     "Source HDF5, plotting and scoring excluded. Target-to-ready spans sum warm synchronous paths "
                     "from target through output-ready frame, without the acquisition clock. GPU UUID, software and runs can differ.",
    ))


def device_identity():
    gpu = hardware()
    cudnn = ctypes.CDLL("libcudnn.so.9").cudnnGetVersion
    cudnn.restype = ctypes.c_size_t
    runtime_cudnn = cudnn()
    if runtime_cudnn < 90800:
        raise RuntimeError(f"Loaded cuDNN {runtime_cudnn}, expected 9.8 or newer")
    emit("FLOW_CUDNN_OK", runtime=runtime_cudnn)
    return dict(gpu_model=(gpu["gpu"] or "").split(",")[0].strip(),
                driver=(gpu["gpu"] or "").split(",")[-1].strip(),
                python=platform.python_version(),
                cudnn=runtime_cudnn,
                versions={p: version(p) for p in ("jax", "jaxlib", "keras", "zea", "h5py", "scikit-image")})


def run(data, reference, official_config, preset, output):
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        archived = validate_baseline(reference, official_config)
        baseline_identity = digest(archived)
        if {name: sha256(preset / name) for name in PRESET_FILES} != PRESET_FILES:
            raise ValueError("Flow preset differs from the verified public release")
        config = read_json(official_config)["config"]
        schedule = warm_schedule(config["min_signal_rate"], config["max_signal_rate"])
        manifest = dict(
            reference_job=1885012, reference_sha256=BASELINE_MANIFEST_SHA, baseline_revision=BASELINE_REV,
            source_sha256=sha256(__file__), adapter_sha256=sha256(Path(__file__).with_name("flow_posterior.py")),
            model_revision=PRESET_REV, zea_revision=ZEA_REV, preset=PRESET_FILES,
            measurement="Original 112x112 mask after 224-to-112 pairwise depth averaging only",
            geometry_status="Exploratory depth-axis assumption; pretraining coordinate geometry unverified",
            cold_steps=COLD_STEPS, warm_schedule=schedule, omega=OMEGA, budget=BUDGET, particles=PARTICLES,
            runtime=device_identity(), pilot_cases=PILOT, own_cases=OWN_COUNT,
            fallback_count=FALLBACK_COUNT, ordered_cases=archived["ordered_cases"],
        )
        if manifest["runtime"]["gpu_model"] != "NVIDIA RTX A6000":
            raise ValueError(f"Expected RTX A6000, got {manifest['runtime']['gpu_model']}")
        ident = digest(manifest)
        manifest_file = output / "manifest.json"
        if manifest_file.exists() and digest(read_json(manifest_file)) != ident:
            raise ValueError("Existing comparison has a different science or runtime identity")
        atomic_json(manifest_file, manifest)
        model, results, limit = None, [], len(archived["ordered_cases"])
        first = {"fixed": True, "own": True, "reference": archived["ordered_cases"][0]}
        for i, name in enumerate(archived["ordered_cases"]):
            if i == limit:
                break
            folder = output / "cases" / Path(name).stem
            folder.mkdir(parents=True, exist_ok=True)
            marker = folder / "complete.json"
            if marker.exists():
                case = read_json(marker)
                if case["case"] != name or case["identity"] != ident:
                    raise ValueError(f"Invalid case receipt: {name}")
            else:
                began = time.perf_counter()
                truth, masks, values, recon, timing, late_s, record = load_case(
                    data, reference, archived, baseline_identity, name,
                )
                if model is None:
                    load_start = time.perf_counter()
                    model = FlowPosterior(preset, schedule)
                    probe = model.validate_guidance(values[0], masks[0], record["seed"])
                    emit("FLOW_GUIDANCE_OK", **probe, device=str(model.jax.devices()[0]),
                         load_and_probe_s=time.perf_counter() - load_start, schedule=schedule)
                    atomic_json(output / f"guidance-{os.environ.get('SLURM_JOB_ID', os.getpid())}.json", probe)
                modes = ("fixed", "own") if i < OWN_COUNT else ("fixed",)
                arms = {}
                for mode in modes:
                    arms[mode] = run_case(model, mode, truth, masks, values, recon, timing, late_s,
                                          record, first.copy(), folder, i < 3, first[mode])
                    first[mode] = False
                case = dict(case=name, identity=ident, arms=arms, wall_s=time.perf_counter() - began,
                            diffusion_trajectory_sha256=record["artifact_sha256"])
                atomic_json(marker, case)
                emit("case", case=name, case_number=i + 1, total=limit, wall_s=case["wall_s"],
                     fixed_s=arms["fixed"]["flow_run_s"], own_s=arms.get("own", {}).get("flow_run_s"))
            results.append(case)
            if i + 1 == PILOT:
                fixed = float(np.mean([r["arms"]["fixed"]["flow_run_s"] for r in results[1:]]))
                extra = float(np.mean([r["wall_s"] - r["arms"]["fixed"]["flow_run_s"] -
                                       r["arms"]["own"]["flow_run_s"] for r in results[1:]]))
                estimated_hours = (len(archived["ordered_cases"]) * (fixed + extra) +
                                   OWN_COUNT * np.mean([r["arms"]["own"]["flow_run_s"] for r in results[1:]])) / 3600
                limit = len(archived["ordered_cases"]) if estimated_hours <= 10.5 else FALLBACK_COUNT
                pilot = dict(cases=i + 1, estimated_full_hours=float(estimated_hours), fixed_limit=limit)
                saved_pilot = output / "pilot.json"
                if saved_pilot.exists() and read_json(saved_pilot) != pilot:
                    raise ValueError("Existing pilot made a different cohort decision")
                atomic_json(saved_pilot, pilot)
                write_report(output, results, time.perf_counter() - started)
                emit("FLOW_PILOT_OK", **pilot)
        if model is not None:
            device = model.jax.devices()[0]
            stats = device.memory_stats() or {}
            atomic_json(output / f"resources-{os.environ.get('SLURM_JOB_ID', os.getpid())}.json", {
                "device": hardware(), "jax_memory": stats,
                "process_peak_rss_kib": __import__("resource").getrusage(0).ru_maxrss if os.name != "nt" else None,
            })
        write_report(output, results, time.perf_counter() - started)
        emit("FLOW_COMPARISON_OK", fixed_cases=len(results), own_cases=sum("own" in r["arms"] for r in results))


def main():
    parser = argparse.ArgumentParser()
    for path in ("data", "reference", "official-config", "preset", "output"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    args = parser.parse_args()
    run(**{key: value.resolve() for key, value in vars(args).items()})


if __name__ == "__main__":
    main()
