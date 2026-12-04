"""SEU entry point for native weight transfer and independent drift controls."""
import argparse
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
from .sequence_belief_eval import METRICS, evaluate_case
from .sequence_belief_run import archived_fixed, describe, resolve_codec, summarize
from .sequence_belief_train import apply_stats, calibrate, seed_for, video
from .sequence_drift import EchoDriftFlow, LocalDriftFlow
from .sequence_drift_train import train


STARTS = ("pretrained", "random")
DRIFT = ("control", "long", "residual", "adaptive", "combined")


def selection_contract(cohort, cfg):
    return dict(cohort=cohort["identity"], frames=cohort["frames"], nfe=cfg["initial_nfe"],
                cases=cohort["cases"]["development"][:cfg["selection_cases"]],
                seed=cfg["seed"], lines=14, policy="fixed", metric="unobserved_mae")


def local_reference(jobs, cohort, cfg, contract):
    folder = jobs / f"sequence-belief-{cfg['local_job']}"
    receipt = read_json(folder / "complete.json")
    manifest = read_json(folder / "manifest.json")
    best = folder / "best.pt"
    if (manifest["cohort"] != cohort or manifest["settings"]["seed"] != contract["seed"]
            or manifest["settings"]["select_cases"] != len(contract["cases"])
            or sha256(best) != receipt["checkpoint_sha256"]
            or sha256(folder / "summary.json") != receipt["summary_sha256"]
            or digest(manifest) != receipt["identity"]):
        raise ValueError("Historical local weights or cohort could not be verified")
    folder = folder / f"evaluation/development_fixed_{contract['nfe']}nfe"
    scores = []
    expected_receipt = digest(dict(checkpoint=receipt["checkpoint_sha256"],
                                   source=manifest["source"]["sequence_belief_run.py"]))
    for name in contract["cases"]:
        result = read_json(folder / Path(name).with_suffix(".json"))
        if (result["case"] != name or result["identity"] != expected_receipt
                or result["frames"] > contract["frames"]
                or any(len(row["lines"]) != 14 for row in result["rows"])):
            raise ValueError("Previous validation case differs from locked protocol")
        scores.append(result["now"]["unobserved_mae"])
    return candidate("local", best, np.mean(scores), contract)


def candidate(arm, weight, value, contract):
    return dict(arm=arm, family="local" if arm == "local" else "echo",
                weight=str(weight), sha256=sha256(weight), validation_mae=float(value),
                contract=contract)


def select_start(records, contract):
    if len(records) != 3 or {r["arm"] for r in records} != {"local", *STARTS}:
        raise ValueError("Expected prior local, pretrained and matched-random candidates")
    for item in records:
        if item["contract"] != contract or not np.isfinite(item["validation_mae"]):
            raise ValueError("Candidate without comparable validation evidence")
        if sha256(Path(item["weight"])) != item["sha256"]:
            raise ValueError("Candidate checkpoint changed")
    return min(records, key=lambda r: (r["validation_mae"], ("local", *STARTS).index(r["arm"])))


def choose_start(jobs, ids, local, contract):
    candidates = [local]
    for arm, job in zip(STARTS, ids, strict=True):
        path = jobs / f"transfer-{arm}-{job}"
        record = read_json(path / "candidate.json")
        if (record["arm"] != arm or Path(record["weight"]) != path / "transfer_best.pt"):
            raise ValueError("Candidate supplied the wrong run or checkpoint")
        candidates.append(record)
    selected = select_start(candidates, contract)
    root = jobs / f"transfer-selection-{ids[0]}-{ids[1]}"
    # Brief blocking lock lets multiple drift jobs all read or write the same receipt.
    root.mkdir(exist_ok=True)
    import fcntl
    with (root / ".selection.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        file = root / "selection.json"
        decision = dict(candidates=candidates, winner=selected)
        if file.exists():
            if read_json(file) != decision:
                raise ValueError("Locked selection changed")
        else:
            atomic_json(file, decision)
    return selected


def endpoint_change(record):
    rows = record["rows"]
    early = rows[5:13] if len(rows) >= 16 else rows[:max(1, len(rows)//2)]
    return {metric: float(np.mean([r["now"][metric] for r in rows[-8:]]) -
                          np.mean([r["now"][metric] for r in early])) for metric in METRICS}


def evaluate(model, data, jobs, output, cohort, device, cfg, weight, arm):
    model.eval()
    torch.cuda.reset_peak_memory_stats(device)
    groups = {}
    steps = cfg["initial_nfe"]
    for role, policy in (("development", "fixed"), ("test", "fixed"),
                         ("test", "active"), ("test", "rotate")):
        key = f"{role}_{policy}"
        names = cohort["cases"][role]
        if role == "development":
            names = names[:cfg["selection_cases"]]
        folder = output / "evaluation" / key
        cases = groups[key] = {}
        for i, name in enumerate(names):
            path = folder / Path(name).with_suffix(".json")
            contract = dict(weight=weight, frames=cohort["frames"], nfe=steps, role=role,
                            case=name, seed=seed_for(cfg["seed"], name), policy=policy,
                            paired_steps=(4 if steps == 2 else 2) if role == "development" and i < 8 else None)
            if path.exists():
                record = read_json(path)
                if record["contract"] != contract:
                    raise ValueError(f"Evaluation identity differs: {path}")
            else:
                clip = video(data, role, name, device, cohort["frames"])
                record = evaluate_case(
                    model, clip, contract["seed"], policy, steps, paired_steps=contract["paired_steps"],
                    sample=path.with_suffix(".npz") if policy == "active" and i < 3 else None,
                )
                record.update(contract=contract, drift=endpoint_change(record))
                if contract["paired_steps"] is not None:
                    reset = len(clip)//2
                    shadow = evaluate_case(model, clip, contract["seed"], policy, steps, reset_at=reset)
                    record["reset"] = dict(
                        frame=reset, frames=len(clip),
                        tail_delta={m: float(np.mean([
                            shadow["rows"][j]["now"][m]-record["rows"][j]["now"][m]
                            for j in range(max(reset, len(clip)-8), len(clip))])) for m in METRICS},
                    )
                atomic_json(path, record)
            cases[name] = record
            if i % 8 == 0 or i + 1 == len(names):
                emit("TRANSFER_CASE", stage=key, count=i+1, total=len(names), seconds=record["wall_s"])
    summary = {key: summarize(list(cases.values())) for key, cases in groups.items()}
    for key, cases in groups.items():
        summary[key]["late8_minus_frames6_to13"] = {
            m: describe([r["drift"][m] for r in cases.values()], m.endswith("mae")) for m in METRICS}
        summary[key]["actual_lines"] = sorted({len(row["lines"]) for r in cases.values() for row in r["rows"]})
    dev = groups["development_fixed"]
    reset = [r["reset"] for r in dev.values() if "reset" in r]
    state_pairs = [(row["same_state_steps"]["quality"], row["now"]) for r in dev.values()
                   for row in r["rows"] if "same_state_steps" in row]
    return dict(arm=arm, checkpoint_sha256=weight, groups=summary, wait_frames=1,
                historical=archived_fixed(jobs, cohort, groups["test_fixed"], 1871404),
                active_minus_rotate={
                    m: describe([a["now"][m]-groups["test_rotate"][n]["now"][m]
                                 for n, a in groups["test_active"].items()], m.endswith("mae"))
                    for m in METRICS},
                reset_tail_delta={m: describe([r["tail_delta"][m] for r in reset], m.endswith("mae"))
                                  for m in METRICS},
                same_state_alternative_minus_primary={
                    m: describe([a[m]-b[m] for a, b in state_pairs], m.endswith("mae")) for m in METRICS},
                peak_evaluation_cuda_bytes=torch.cuda.max_memory_allocated(device))


def run(task, data, jobs, assets, output):
    tokens = task.split("-")
    arm = tokens[1]
    if not ((tokens[0] == "transfer" and len(tokens) == 2 and arm in STARTS)
            or (tokens[0] == "drift" and len(tokens) == 4 and arm in DRIFT
                and all(t.isdecimal() for t in tokens[2:]))):
        raise ValueError(f"Unknown task {task}")
    cfg = yaml.safe_load((ROOT / "configs/sequence_transfer.yaml").read_text(encoding="utf-8"))
    cohort = lock_cohort(ROOT / "configs/acceleration_core.yaml", ROOT / "configs/splits/split.yaml")
    if [len(cohort["cases"][r]) for r in FOLDS] != [1024, 128, 128] or cohort["frames"] != 64:
        raise ValueError("Expected exact joint 1024/128/128 cohort with 64-frame evaluation")
    device = configure(False, min(3, len(os.sched_getaffinity(0))))
    output.mkdir(exist_ok=True, parents=True)
    with run_lock(output):
        torch.manual_seed(cfg["seed"])
        contract = selection_contract(cohort, cfg)
        init = None
        if arm not in STARTS:
            local = local_reference(jobs, cohort, cfg, contract)
            init = choose_start(jobs, tokens[2:], local, contract)
        external = init is None or init["family"] == "echo"
        identity = dict(task=task, settings=cfg, contract=contract, start=init,
                        revision=(output / "revision.txt").read_text(encoding="utf-8").strip(),
                        environment=environment(device), precision="FP32, TF32 off",
                        cohort=cohort, particles=4)
        if external:
            if not (assets / "ready").is_file():
                raise FileNotFoundError("Verified EchoLVFM assets are required")
            identity["assets"] = {name: sha256(assets / name) for name in (
                "model.py", "linear.yaml", "camus_scaling.pt", "linear.safetensors",
                "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
            )}
        marker = output / "manifest.json"
        if marker.is_file() and read_json(marker) != identity:
            raise ValueError("Existing experiment uses a different source, configuration or hardware")
        atomic_json(marker, identity)
        if external:
            model = EchoDriftFlow(assets, pretrained=(arm == "pretrained"))
            emit("TRANSFER_WEIGHTS", arm=arm, loaded=model.loaded_tensors, backbone=model.backbone_tensors)
        else:
            codec, _ = resolve_codec(jobs, cohort, cfg["codec_job"])
            model = LocalDriftFlow(codec["model"]["width"], codec["model"]["latent_channels"], 48)
        if init is not None:
            model.load_state_dict(load(init["weight"])["model"], strict=True)
        model.set_correction(arm)
        model.to(device)
        if init is None:
            scales = output / "scales.json"
            if not scales.exists():
                values = calibrate(model, data, cohort["cases"]["train"], device, cfg["seed"])
                values.update(latent_mean=[0.0]*4, latent_std=[1.0]*4)
                atomic_json(scales, values)
            apply_stats(model, read_json(scales))
        torch.cuda.reset_peak_memory_stats(device)
        emit("TRANSFER_TRAIN", arm=arm, updates=cfg["updates"], start=init)
        weight, value = train(model, data, cohort, output, digest(identity), cfg, device,
                              arm=arm, steps=cfg["initial_nfe"])
        decision = candidate(arm, weight, value, contract)
        decision["family"] = "echo" if external else "local"
        atomic_json(output / "candidate.json", decision)
        emit("TRANSFER_SELECTED", **decision)
        peak = torch.cuda.max_memory_allocated(device)
        results = evaluate(model, data, jobs, output, cohort, device, cfg, decision["sha256"], arm)
        atomic_json(output / "summary.json", dict(**results, selected=decision, start=init, peak_train_bytes=peak))
        atomic_json(output / "complete.json", dict(identity=digest(identity),
                    checkpoint_sha256=decision["sha256"], summary_sha256=sha256(output / "summary.json")))
        emit("TRANSFER_COMPLETE", arm=arm, output=str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    for name in ("data", "jobs", "assets", "output"):
        parser.add_argument("--" + name, type=lambda p: Path(p).resolve(), required=True)
    run(**vars(parser.parse_args()))
