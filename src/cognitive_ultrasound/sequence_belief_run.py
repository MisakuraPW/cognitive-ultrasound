"""One SEU job: train, select with validation, then test the frozen sequence flow."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from .acceleration_cohort import FOLDS, lock_cohort
from .config import ROOT
from .fast_belief.runner import configure, environment, load
from .preparation.common import atomic_json, digest, emit, read_json
from .preparation.suite import run_lock
from .provenance import sha256
from .sequence_belief import SequenceFlow
from .sequence_belief_eval import METRICS, evaluate_case
from .sequence_belief_train import apply_stats, calibrate, fit, seed_for, video
from .speedbench import fingerprint


def codec_matches_training_cohort(manifest, cohort):
    return (manifest["common_cohort"] == cohort["identity"]
            and manifest["split_sha256"] == cohort["split_sha256"]
            and all(manifest["cohorts"][role] == cohort["cases"][role] for role in ("train", "development"))
            and manifest["cohorts"]["test"] == [])


def resolve_codec(jobs, cohort, codec_job):
    folders = [jobs / f"bf-core-{codec_job}"]
    for folder in folders:
        bf = folder / "belief"
        if not all(p.is_file() for p in (folder / "cohort.json", bf / "complete.json", bf / "manifest.json")):
            continue
        if read_json(folder / "cohort.json") != cohort:
            continue
        receipt = read_json(bf / "complete.json")
        manifest = read_json(bf / "manifest.json")
        if receipt["status"] != "completed" or receipt["cpu_functional"]:
            continue
        if not codec_matches_training_cohort(manifest, cohort):
            raise ValueError("Formal codec run has a different training cohort")
        codec = bf / "codec" / "best.pt"
        prior = load(bf / "prior" / "last.pt")
        selected_sha = sha256(codec)
        holder = load(codec)
        if (prior["state"]["parent_best_sha256"] != selected_sha or
                holder["state"]["identity"] != receipt["identity"] or holder["state"]["stage"] != "codec"):
            raise ValueError("Formal codec checkpoint provenance mismatch")
        cfg = read_json(bf / "config.json")
        if cfg["precision"] != "fp32":
            raise ValueError("Expected the frozen FP32 codec")
        architecture = cfg["model"]
        weights = {k.removeprefix("codec."): v for k, v in holder["model"].items() if k.startswith("codec.")}
        return dict(job=folder.name, folder=str(folder), sha256=selected_sha, model=architecture,
                    cohort=cohort["identity"]), weights
    raise FileNotFoundError("Verified bf-core codec with the exact 1024/128/128 cohort required")


def describe(differences, better_low=False):
    parsed = np.asarray(differences, dtype=float)
    avg = float(parsed.mean())
    margin = float(1.96 * parsed.std(ddof=1) / np.sqrt(len(parsed))) if len(parsed) > 1 else 0
    return dict(mean=avg, ci95=[avg-margin, avg+margin] if len(parsed)>1 else None,
                cases=len(parsed), improved=int(np.count_nonzero(parsed < 0 if better_low else parsed > 0)))


def summarize(records):
    keys = {
        "now": "now", "particle_mean": "mean", "delay": "late_delta",
        "delay_particle_mean": "late_mean_delta", "measurement_intervention": "new_evidence_delta",
    }
    result = {}
    for group, field in keys.items():
        result[group] = {
            metric: (describe([r[field][metric] for r in records if r[field] is not None], metric.endswith("mae"))
                     if group.startswith("delay") or group == "measurement_intervention"
                     else float(np.mean([r[field][metric] for r in records]))) for metric in METRICS
        } if any(r[field] is not None for r in records) else None
    result.update(cases=len(records), frames=sum(r["frames"] for r in records),
                  angle_coverage=float(np.mean([r["angle_coverage"] for r in records])),
                  crps=float(np.mean([r["crps"] for r in records])),
                  crps_unseen_angles=float(np.mean([r["unseen_angle_crps"] for r in records])),
                  dispersion_bins=[
                      {key: float(np.mean([r["dispersion_bins"][i][key] for r in records]))
                       for key in ("dispersion", "error")} for i in range(4)
                  ],
                  observed_mae_before_projection=float(np.mean([r["projection_pre_mae"] for r in records])),
                  observed_max_after_projection=max(r["projection_post_max"] for r in records))
    for section in ("early", "middle", "late"):
        slot = ("early", "middle", "late").index(section)
        result[section + "_now"] = {
            metric: float(np.mean([np.mean([r["rows"][i]["now"][metric] for i in np.array_split(
                np.arange(r["frames"]), 3)[slot]]) for r in records])) for metric in METRICS
        }
    for scope in ("warm_action", "warm_display", "steady_action", "steady_display"):
        result[scope] = {key: float(np.mean([r[scope][key] for r in records]))
                         for key in ("mean_s", "p50_s", "p95_s")}
        result[scope]["fps"] = 1 / result[scope]["mean_s"]
    for scope in ("cold_action_s", "cold_display_s", "late_read_increment_s", "wall_s"):
        result[scope] = float(np.mean([r[scope] for r in records]))
    return result


def archived_fixed(jobs, cohort, ours, historical_job):
    """Compare only verified per-case fixed-mask results from the existing common bench."""
    halls = [jobs / f"accel-core-test-{historical_job}"]
    for hall in halls:
        if not (hall / "cohort.json").is_file() or read_json(hall / "cohort.json") != cohort:
            continue
        for bench in sorted(hall.glob("benchmark*"), reverse=True):
            if not (bench / "status.json").is_file() or read_json(bench / "status.json")["status"] != "completed":
                continue
            result = {}
            for method in ("official", "jax_coarse4", "seqdiff_plus", "fast_belief", "interpolation"):
                pairs = []
                for name, case in ours.items():
                    folder = bench / method / "fixed" / Path(name).stem
                    if not (folder / "complete.json").is_file():
                        continue
                    rec = read_json(folder / "complete.json")
                    if rec["case"] != name or rec["method"] != method or rec["frames"] != case["frames"]:
                        raise ValueError("Historical fixed comparison case or frame coverage differs")
                    checksum = rec["artifacts"]["frames.json"]
                    if sha256(folder / "frames.json") != checksum:
                        raise ValueError("Historical case integrity failed")
                    frames = read_json(folder / "frames.json")
                    if any(f["actual_lines"] != 14 for f in frames):
                        raise ValueError("Historical fixed comparison budget differs")
                    pairs.append((case, rec))
                if pairs:
                    env = bench / f"{method}.environment.json"
                    result[method] = dict(
                        cases=len(pairs), new_minus_archived={
                            k: describe([a["now"][k]-b["quality"][k] for a,b in pairs], k.endswith("mae"))
                            for k in METRICS},
                        archived_gpu=read_json(env).get("hardware", {}).get("gpu") if env.is_file() else None,
                        archived_action_ready_s=None,
                        archived_model_wall_s=float(np.mean([b["warm"]["mean_s"] for _,b in pairs])),
                        new_display_path_s=float(np.mean([a["steady_display"]["mean_s"] for a,_ in pairs])),
                    )
            return dict(source=str(bench), results=result)
    return dict(source=None, reason="No verified completed common benchmark with this cohort")


def run_eval(model, data, jobs, output, cohort, cfg, device, selected_hash, preheat_path):
    torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    all_modes = {}
    file_lock = digest(dict(checkpoint=selected_hash, source=sha256(Path(__file__))))
    for role in ("development", "test"):
        names = cohort["cases"][role]
        modes = [("fixed", 4), ("active", 4), ("rotate", 4)]
        if role == "development":
            modes.append(("fixed", 2))
        for policy, steps in modes:
            key = f"{role}_{policy}_{steps}nfe"
            limit = cfg["select_cases"] if steps == 2 else len(names)
            emit("SEQ_FLOW_EVAL", stage=key, cases=limit)
            records = {}
            for i, name in enumerate(names[:limit]):
                folder = output / "evaluation" / key
                marker = folder / (Path(name).stem + ".json")
                if marker.exists():
                    result = read_json(marker)
                    if result["identity"] != file_lock or result["case"] != name:
                        raise ValueError("Case receipt belongs to another checkpoint")
                    for extension, checksum in result["sample_hashes"].items():
                        if sha256(marker.with_suffix(extension)) != checksum:
                            raise ValueError("Case sample was changed")
                else:
                    sample = marker.with_suffix(".npz") if i < 3 and policy == "active" else None
                    result = evaluate_case(model, video(data, role, name, device, cohort["frames"]),
                                           seed_for(cfg["seed"], name), policy, steps,
                                           ablate=(role == "development" and policy == "active" and i < 8),
                                           sample=sample)
                    hashes = {ext: sha256(sample.with_suffix(ext)) for ext in (".png", ".npz")} if sample else {}
                    result.update(case=name, identity=file_lock, sample_hashes=hashes)
                    atomic_json(marker, result)
                    if i % 8 == 0 or i + 1 == limit:
                        emit("SEQ_FLOW_CASE", stage=key, count=i+1, total=limit, seconds=result["wall_s"])
                records[name] = result
            all_modes[key] = records
    preheat_hash = sha256(preheat_path)
    preheat = output / "preheat_validation.json"
    if preheat.exists():
        preheat_description = read_json(preheat)
        if preheat_description["checkpoint_sha256"] != preheat_hash:
            raise ValueError("Preheat checkpoint differs from its descriptive evaluation")
    else:
        model.load_state_dict(load(preheat_path, device)["model"], strict=True)
        model.eval()
        rows = [evaluate_case(model, video(data, "development", name, device, cohort["frames"]),
                              seed_for(cfg["seed"], name), "fixed", full=False,
                              noise_source=True)["now"]["unobserved_mae"]
                for name in cohort["cases"]["development"][:cfg["select_cases"]]]
        preheat_description = dict(checkpoint_sha256=preheat_hash, cases=len(rows), fixed_mae=float(np.mean(rows)),
                                   protocol="Two-epoch noise-source checkpoint evaluated with noise-source rollout")
        atomic_json(preheat, preheat_description)
    summary = {k: summarize(list(records.values())) for k, records in all_modes.items()}
    comparisons = {}
    for lhs, rhs in (("development_active_4nfe", "development_rotate_4nfe"),
                     ("test_active_4nfe", "test_rotate_4nfe"),
                     ("development_fixed_2nfe", "development_fixed_4nfe")):
        pairs = [(r, all_modes[rhs][name]) for name, r in all_modes[lhs].items()]
        comparisons[lhs + "_minus_" + rhs] = {
            k: describe([a["now"][k]-b["now"][k] for a,b in pairs], k.endswith("mae")) for k in METRICS}
    historical = archived_fixed(jobs, cohort, all_modes["test_fixed_4nfe"], cfg["historical_job"])
    atomic_json(output / "summary.json", dict(groups=summary, comparisons=comparisons,
                historical=historical, peak_cuda_bytes=torch.cuda.max_memory_allocated(device),
                preheat=preheat_description, wait_frames=1, selected_checkpoint_sha256=selected_hash))
    table = output / "cases.csv"
    temp = table.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["protocol", "case", "frames", *METRICS, "late_psnr_delta", "action_p95_s"])
        for key, rows in all_modes.items():
            for case, record in rows.items():
                writer.writerow([key, case, record["frames"], *(record["now"][k] for k in METRICS),
                                 record["late_delta"]["psnr"], record["warm_action"]["p95_s"]])
    temp.replace(table)


def run(data, jobs, output):
    device = configure(False, min(4, len(os.sched_getaffinity(0))))
    cfg_path = ROOT / "configs/sequence_belief.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        torch.manual_seed(cfg["seed"])
        cohort = lock_cohort(ROOT / "configs/acceleration_core.yaml", ROOT / "configs/splits/split.yaml")
        if [len(cohort["cases"][r]) for r in FOLDS] != [1024, 128, 128] or cohort["frames"] != 64:
            raise ValueError("Expected official school 1024/128/128 comparison cohort")
        manifest_file = output / "manifest.json"
        previous = read_json(manifest_file) if manifest_file.exists() else None
        codec, weights = resolve_codec(jobs, cohort, cfg["codec_job"])
        env = environment(device)
        # Timing and exact checkpoint continuation use the same model and runtime class.
        runtime = {k: env[k] for k in ("python", "torch", "numpy", "cuda", "gpu", "cudnn", "driver")}
        manifest = dict(cohort=cohort, codec=codec, runtime=runtime, settings=cfg,
                        normalization="CASL [-60,0] dB mapped linearly to [-1,1]",
                        source={p.name: sha256(p) for p in Path(__file__).parent.glob("sequence_belief*.py")},
                        inputs={name: fingerprint(data / split / name)
                                for role, split in FOLDS.items() for name in cohort["cases"][role]})
        if previous is not None and previous != manifest:
            raise ValueError("Run identity changed; existing results have been preserved")
        if previous is None:
            atomic_json(manifest_file, manifest)
        identity = digest(manifest)
        source = codec["model"]
        model = SequenceFlow(source["width"], source["latent_channels"], cfg["width"]).to(device)
        torch.cuda.reset_peak_memory_stats(device)
        model.codec.load_state_dict(weights, strict=True)
        stats_file = output / "scales.json"
        if stats_file.exists():
            saved = read_json(stats_file)
            if saved["identity"] != identity:
                raise ValueError("Calibration scales belong to a different run")
        else:
            emit("SEQ_FLOW_CALIBRATE", cases=len(cohort["cases"]["train"]), codec=codec["job"])
            saved = dict(identity=identity, stats=calibrate(model, data, cohort["cases"]["train"], device, cfg["seed"]))
            atomic_json(stats_file, saved)
        apply_stats(model, saved["stats"])
        best = fit(model, data, cohort, output, identity, cfg, device)
        atomic_json(output / "training_resources.json", dict(
            peak_cuda_bytes=torch.cuda.max_memory_allocated(device),
            note="Peak in this process invocation, including warm training or checkpoint restore",
        ))
        model.load_state_dict(load(best, device)["model"], strict=True)
        checksum = sha256(best)
        emit("SEQ_FLOW_LOCKED", sha256=checksum, training_updates=load(output / "last.pt")["state"]["updates"])
        run_eval(model, data, jobs, output, cohort, cfg, device, checksum, output / "preheat.pt")
        atomic_json(output / "complete.json", dict(checkpoint_sha256=checksum,
                    summary_sha256=sha256(output / "summary.json"), identity=identity))
        emit("SEQ_FLOW_COMPLETE", output=str(output), checkpoint_sha256=checksum)


def main():
    p = argparse.ArgumentParser()
    for name in ("data", "jobs", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    run(**{k: v.resolve() for k, v in vars(p.parse_args()).items()})


if __name__ == "__main__":
    main()
