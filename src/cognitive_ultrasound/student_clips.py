"""Random case clips, bounded recurrent training, and measured closed-loop early stopping."""

import argparse
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .fast_belief.runner import checkpoint, configure, environment, load, restore, save
from .preparation.common import atomic_json, digest, emit, read_json
from .provenance import sha256
from .sequence_belief_train import seed_for
from .student_flow import (
    CHART,
    PARTICLES,
    StudentFlow,
    fp32_attention,
    latent_alignment_loss,
    to_tokens,
)
from .student_protocol import (
    CANDIDATES,
    CLIP_FIELDS,
    CLIP_PROTOCOL,
    LARGE_PROTOCOLS,
    artifact,
    grouped_quality,
    verified_teacher,
)
from .student_train import lock_model_run, run_acquisition

CHECKPOINT_INTERVAL = 100


class ClipCorpus:
    def __init__(self, teacher, contract):
        self.teacher = teacher
        self.config = contract["clip_config"]
        self.names = contract["groups"]["train"]
        self.count = {name: contract["files"][name]["count"] for name in self.names}
        self.length = 1 + self.config["warmup"] + self.config["supervised"]
        self.shards = {}
        if min(self.count.values()) < self.length:
            raise ValueError(
                "A locked training case is too short for the requested clip"
            )

    def plan(self, update):
        rng = np.random.default_rng(seed_for(self.config["seed"], "clip-plan", update))
        ids = rng.choice(len(self.names), size=self.config["batch"], replace=False)
        names = [self.names[i] for i in ids]
        return [
            (name, int(rng.integers(self.count[name] - self.length + 1)))
            for name in names
        ]

    def shard(self, name):
        if name not in self.shards:
            path = artifact(self.teacher, "clip_shards", "train", name, ".npy")
            marker = read_json(path.with_suffix(".json"))
            origin = read_json(
                artifact(self.teacher, "teacher", "train", name, ".json")
            )
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if (
                array.shape != (self.count[name],)
                or array.dtype != np.dtype(list(CLIP_FIELDS))
                or marker["frames"] != self.count[name]
                or marker["teacher"] != origin["sha256"]
            ):
                raise ValueError(f"Invalid committed clip shard: {name}")
            self.shards[name] = array
        return self.shards[name]

    def batch(self, selections, device):
        arrays = [self.window(name, start) for name, start in selections]
        mask, pair, scores, packed = (
            np.stack([a[key] for a in arrays], axis=1)
            for key in ("mask", "posterior", "raw_scores", "measurements")
        )
        if not np.all(mask.sum(-1) == 14):
            raise ValueError(
                "Each clip requires fourteen measured columns at every step"
            )
        # NPZ measurements are sorted by ascending physical angle separately for every frame/case.
        columns = np.nonzero(mask)[-1].reshape(*mask.shape[:-1], 14)
        values = torch.as_tensor(packed.swapaxes(-1, -2).copy(), device=device)
        ids = torch.as_tensor(columns, device=device)
        measured = values.new_zeros((*values.shape[:-1], 112)).scatter_(
            -1, ids.unsqueeze(-2).expand_as(values), values
        )
        return (
            measured,
            torch.as_tensor(mask, device=device),
            torch.as_tensor(pair, device=device),
            torch.as_tensor(scores, device=device),
        )

    def window(self, name, start):
        return self.shard(name)[start : start + self.length]


def training_noise(config, update, device):
    rng = torch.Generator(device=device).manual_seed(
        seed_for(config["seed"], "clip-noise", update)
    )
    b = config["batch"]
    warm = config["warmup"] + config["supervised"]
    first = torch.randn(b, 2, *CHART, generator=rng, device=device)
    noise = torch.randn(warm, b, PARTICLES, *CHART, generator=rng, device=device)
    time_draw = torch.rand(config["supervised"], b, generator=rng, device=device)
    return first, noise, time_draw


def clip_loss(model, batch, noise, warmup):
    measured, mask, teacher, score = batch
    first, eps, clocks = noise
    with torch.no_grad():
        state = model.initialize(teacher[0], mask[0], measured[0], first)
        for t in range(1, warmup + 1):
            state = model.advance(
                state, measured[t], mask[t], to_tokens(eps[t - 1], model.layout), 2
            )
    losses = []
    for t in range(warmup + 1, len(measured)):
        noise_t = to_tokens(eps[t - 1], model.layout)
        loss, terms = latent_alignment_loss(
            model,
            state,
            measured[t],
            mask[t],
            teacher[t],
            score[t],
            clocks[t - warmup - 1],
            noise_t,
        )
        losses.append(torch.stack((loss, *terms)))
        if t + 1 < len(measured):
            # Backpropagate through only the supervised recurrence. The trajectory never
            # consumes these teacher targets after the initial posterior at t=0.
            state = model.advance(state, measured[t], mask[t], noise_t, 2)
    return torch.stack(losses).mean(0)


def update_model(model, optimizer, corpus, update, device):
    cfg = corpus.config
    plan = corpus.plan(update)
    if hasattr(corpus, "prefetch"):
        corpus.prefetch(update + 1)
    first, eps, clocks = training_noise(cfg, update, device)
    terms = torch.zeros(5, device=device)
    optimizer.zero_grad(set_to_none=True)
    for lo in range(0, cfg["batch"], cfg["microbatch"]):
        hi = lo + cfg["microbatch"]
        inputs = corpus.batch(plan[lo:hi], device)
        with fp32_attention(model.family != "grid"):
            loss = clip_loss(
                model,
                inputs,
                (first[lo:hi], eps[:, lo:hi], clocks[:, lo:hi]),
                cfg["warmup"],
            )
            (loss[0] / (cfg["batch"] // cfg["microbatch"])).backward()
        terms += loss.detach()
    try:
        if not torch.isfinite(terms).all():
            raise FloatingPointError("Non-finite forward loss")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    except (FloatingPointError, RuntimeError):
        bad = [
            name
            for name, param in model.named_parameters()
            if param.grad is not None and not torch.isfinite(param.grad).all()
        ]
        emit(
            "STUDENT_CLIP_NONFINITE",
            update=update,
            plan=plan,
            bad_gradients=bad,
            candidate=model.family,
        )
        raise
    optimizer.step()
    return (terms / (cfg["batch"] // cfg["microbatch"])).cpu().tolist()


def train_round(model, corpus, output, device, stage, stamp, *, update_fn=None):
    if update_fn is None:
        update_fn = update_model
    cfg = corpus.config
    target = stage * cfg["validation_interval"]
    if not 1 <= target <= cfg["max_updates"]:
        raise ValueError("Invalid training stage")
    weight = output / f"checkpoint-round-{stage}.pt"
    report = output / "round_training" / f"{stage}.json"
    if report.is_file():
        receipt = read_json(report)
        if receipt["identity"] != stamp or receipt["checkpoint_sha256"] != sha256(
            weight
        ):
            raise ValueError("Committed training stage changed")
        return weight
    last = output / "last.pt"
    state = dict(
        identity=stamp,
        updates=0,
        seconds=0.0,
        peak_cuda_bytes=0,
        interval_losses=[0.0] * 5,
        interval_updates=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    if last.is_file():
        saved = load(last, device)
        if saved["state"]["identity"] != stamp:
            raise ValueError("Training environment, schedule, or teacher changed")
        state = restore(saved, model, optimizer)
    previous = target - cfg["validation_interval"]
    previous_decision = output / "validation" / f"{stage - 1}.json"
    if not previous <= state["updates"] <= target:
        raise ValueError("Stages must be trained in order")
    if previous and not previous_decision.is_file():
        raise ValueError("Previous validation decision is missing")
    if "lr_factor" in cfg:
        expected = cfg["learning_rate"]
        if previous:
            rate = read_json(previous_decision)["lr_schedule"]
            if rate["stage"] != stage - 1 or rate["stop"] is not None:
                raise ValueError(
                    "Cannot train after a stopped or mismatched validation decision"
                )
            expected = rate["next_lr"]
        if state["updates"] == previous:
            for group in optimizer.param_groups:
                group["lr"] = expected
        elif state.get("epoch_lr") != expected or any(
            group["lr"] != expected for group in optimizer.param_groups
        ):
            raise ValueError(
                "Resumed optimizer does not match the locked validation-driven rate"
            )
        state["epoch_lr"] = expected
    if state["updates"] == previous:
        state["interval_updates"] = 0
        state["interval_losses"] = [0.0] * 5
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    for update in range(state["updates"], target):
        started = time.perf_counter()
        losses = update_fn(model, optimizer, corpus, update, device)
        state["updates"] = update + 1
        state["seconds"] += time.perf_counter() - started
        state["interval_updates"] += 1
        state["interval_losses"] = [
            a + b for a, b in zip(state["interval_losses"], losses, strict=True)
        ]
        if device.type == "cuda":
            state["peak_cuda_bytes"] = max(
                state["peak_cuda_bytes"], torch.cuda.max_memory_allocated(device)
            )
        snapshot_due = (
            cfg.get("snapshot_interval")
            and state["updates"] % cfg["snapshot_interval"] == 0
        )
        if (
            snapshot_due
            or state["updates"] % CHECKPOINT_INTERVAL == 0
            or state["updates"] == target
        ):
            if snapshot_due:
                save(
                    output / f"checkpoint-update-{state['updates']}.pt",
                    dict(
                        model=model.state_dict(),
                        identity=stamp,
                        updates=state["updates"],
                    ),
                )
            save(last, checkpoint(model, optimizer, state))
            emit(
                "STUDENT_CLIP_TRAIN",
                stage=stage,
                updates=state["updates"],
                target=target,
                loss=losses[0],
            )
    if state["interval_updates"] != cfg["validation_interval"]:
        raise ValueError("Clip stage update accounting disagrees")
    save(
        weight, dict(model=model.state_dict(), identity=stamp, updates=state["updates"])
    )
    frames = state["updates"] * cfg["batch"] * cfg["supervised"]
    exposure = (
        corpus.coverage(state["updates"]) if hasattr(corpus, "coverage") else None
    )
    atomic_json(
        report,
        dict(
            identity=stamp,
            stage=stage,
            updates=state["updates"],
            frames=frames,
            seconds=state["seconds"],
            supervised_frames_per_s=frames / state["seconds"],
            peak_cuda_bytes=state["peak_cuda_bytes"],
            checkpoint_sha256=sha256(weight),
            warmup_frames=state["updates"] * cfg["batch"] * cfg["warmup"],
            interval_losses=[
                v / state["interval_updates"] for v in state["interval_losses"]
            ],
            next_plan_update=state["updates"],
            cache=corpus.statistics() if hasattr(corpus, "statistics") else None,
            coverage=exposure,
            epochs=(
                state["updates"] / cfg["updates_per_epoch"]
                if "updates_per_epoch" in cfg
                else None
            ),
            learning_rate=optimizer.param_groups[0]["lr"],
            effective_batch=cfg["batch"],
        ),
    )
    return weight


def stop_decision(history, cfg):
    best = max(history, key=lambda row: row["quality"]["all"]["psnr"])
    anchor = float("-inf")
    stale = 0
    for row in history:
        value = row["quality"]["all"]["psnr"]
        if value >= anchor + cfg["min_psnr_improvement_db"]:
            anchor = value
            stale = 0
        else:
            stale += 1
    enough = len(history) >= cfg["minimum_validations"]
    stop = "patience" if enough and stale >= cfg["patience"] else None
    if stop is None and history[-1]["updates"] == cfg["max_updates"]:
        stop = "budget"
    return best["stage"], stale, stop


def plateau_schedule(history, cfg):
    """Replay the epoch ledger into the same next LR, anchor and patience counters."""
    lr = cfg["learning_rate"]
    floor = cfg["min_learning_rate"]
    stale = 0
    reductions = 0
    anchor = float("-inf")
    trace = []
    for row in history:
        if row["learning_rate"] != lr:
            raise ValueError("Full validation was produced by a different LR schedule")
        psnr = row["quality"]["all"]["psnr"]
        if psnr >= anchor + cfg["min_psnr_improvement_db"]:
            anchor = psnr
            stale = 0
        else:
            stale += 1
        next_lr = lr
        stop = None
        if lr > floor and stale >= cfg["lr_plateau_patience"]:
            next_lr = max(floor, lr * cfg["lr_factor"])
            stale = 0
            reductions += 1
        if (
            lr <= floor
            and stale >= cfg["patience"]
            and row["stage"] >= cfg["minimum_validations"]
        ):
            stop = "plateau_after_lr_recovery"
        if stop is None and row["updates"] >= cfg["max_updates"]:
            stop = "budget"
        trace.append(
            dict(
                stage=row["stage"],
                lr=lr,
                next_lr=next_lr,
                plateau_anchor_psnr=anchor,
                stale=stale,
                reductions=reductions,
                stop=stop,
            )
        )
        lr = next_lr
    best = max(history, key=lambda row: row["quality"]["all"]["psnr"])
    return best["stage"], trace[-1], trace


def allocation_estimate(history, cfg, testing_frames, *, now_s, end_s=None):
    """Budget Slurm segments from observed costs without changing the training target."""
    previous_training = history[-2]["seconds"] if len(history) > 1 else 0.0
    training_s = history[-1]["seconds"] - previous_training
    validation_s = history[-1]["validation_seconds"]
    lines_s = history[-1]["committed_replay_s"]
    if history[-1].get("validation_warm_steps", 50) == 4:
        # Midpoint test has one 2-NFE mode and a different backend cost.
        test_replay_s = 0.163 * testing_frames
    else:
        test_replay_s = lines_s * 2 * testing_frames / history[-1]["validation_frames"]
    segment = dict(
        epoch_training_s=training_s,
        full_validation_s=validation_s,
        projected_test_replay_s=test_replay_s,
        remaining_validation_rounds=(cfg["max_updates"] - history[-1]["updates"])
        // cfg["validation_interval"],
    )
    if end_s is not None:
        remaining = max(0, end_s - now_s)
        # Reserve a margin for staged I/O and environment restarts.
        per_round = 1.15 * (training_s + validation_s)
        segment.update(
            slurm_remaining_s=remaining,
            additional_complete_rounds_estimate=(
                int(remaining // per_round) if per_round > 0 else 0
            ),
        )
    return segment


def decide(output, contract, stage, validation_seconds):
    marker = output / "validation" / f"{stage}.json"
    train = read_json(output / "round_training" / f"{stage}.json")
    names = contract["learning_cases"]
    full_validation = contract.get("full_validation")
    val_count = contract.get("validation_case_count", 500)
    if full_validation and (len(names) != val_count or len(set(names)) != val_count):
        raise ValueError(
            f"Only {val_count} complete validation cases can decide this study"
        )
    rows = []
    committed_acquisition_seconds = 0.0
    section = f"round-{stage}-2nfe"
    for name in names:
        replay = read_json(artifact(output, "replay", section, name, ".json"))
        acquired = read_json(artifact(output, "acquired", section, name, ".json"))
        if (
            acquired["checkpoint"] != train["checkpoint_sha256"]
            or replay["acquired_sha"] != acquired["sha256"]
            or replay["case"] != name
            or replay["lines"] != 14
            or any(line != 14 for line in replay["actual_lines"])
        ):
            raise ValueError(
                "Validation changed the trained checkpoint or measured trajectory"
            )
        if full_validation and (
            replay["frames"] != contract["validation_files"][name]["count"]
            or len(replay["actual_lines"]) != replay["frames"]
            or replay["warm_steps"] != contract["validation_warm_steps"]
        ):
            raise ValueError("Formal validation did not cover every frame")
        rows.append(replay)
        committed_acquisition_seconds += acquired.get("case_compute_s", 0.0)
    quality = grouped_quality(rows)
    if not all(np.isfinite(v) for phase in quality.values() for v in phase.values()):
        raise ValueError("Non-finite validation scores")
    acquisition = read_json(output / "round_acquisition" / f"{stage}.json")
    current = dict(
        **train,
        quality=quality,
        cases=len(rows),
        validation_seconds=validation_seconds + acquisition["seconds"],
        validation_acquisition_seconds=acquisition["seconds"],
        validation_replay_seconds=validation_seconds,
    )
    if full_validation:
        current.update(
            validation_policy=full_validation,
            validation_frames=sum(x["frames"] for x in rows),
            validation_identity=contract["full_validation_identity"],
            validation_warm_steps=contract["validation_warm_steps"],
            committed_acquisition_s=committed_acquisition_seconds,
            committed_replay_s=sum(x["replay_s"] for x in rows),
        )
    previous = [
        read_json(output / "validation" / f"{i}.json")["result"]
        for i in range(1, stage)
    ]
    history = previous + [current]
    if full_validation and any(
        row["validation_identity"] != contract["full_validation_identity"]
        or row["cases"] != val_count
        for row in history
    ):
        raise ValueError("Validation history changed cohorts")
    cfg = contract["clip_config"]
    lr_schedule = None
    trace = None
    if full_validation and "lr_factor" in cfg:
        chosen, lr_schedule, trace = plateau_schedule(history, cfg)
        stale, stop = lr_schedule["stale"], lr_schedule["stop"]
    else:
        chosen, stale, stop = stop_decision(history, cfg)
    if full_validation:
        deadline = os.environ.get("SLURM_JOB_END_TIME", "")
        counts = contract["files"]
        test_frames = sum(counts[name]["count"] for name in contract["groups"]["test"])
        estimate = allocation_estimate(
            history,
            contract["clip_config"],
            test_frames,
            now_s=time.time(),
            end_s=int(deadline) if deadline.isdigit() else None,
        )
        atomic_json(output / "validation" / f"{stage}-allocation.json", estimate)
        emit("FULL_VAL_ALLOCATION", stage=stage, **estimate)
    if stop:
        best = history[chosen - 1]
        weight = output / f"checkpoint-round-{chosen}.pt"
        if sha256(weight) != best["checkpoint_sha256"]:
            raise ValueError("Best validation weight changed")
        pending = output / "selected.tmp"
        shutil.copyfile(weight, pending)
        pending.replace(output / "selected.pt")
        atomic_json(
            output / "training.json",
            dict(
                **train,
                validation_seconds=sum(x["validation_seconds"] for x in history),
                stopped=stop,
                stale_validations=stale,
                validations=len(history),
                lr_schedule=trace,
            ),
        )
        atomic_json(
            output / "selected.json",
            dict(
                milestone=chosen,
                curve=history,
                checkpoint_sha256=best["checkpoint_sha256"],
                stop=stop,
                validation_policy=full_validation,
                lr_schedule=trace,
            ),
        )
    atomic_json(
        marker,
        dict(
            result=current,
            selected_round=chosen,
            stale_validations=stale,
            stop=stop,
            lr_schedule=lr_schedule,
        ),
    )
    emit(
        "STUDENT_CLIP_VALIDATION",
        stage=stage,
        best_round=chosen,
        stale=stale,
        stop=stop,
        next_lr=lr_schedule["next_lr"] if lr_schedule else None,
        **quality["all"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "decide"))
    parser.add_argument("--candidate", required=True, choices=CANDIDATES)
    for key in ("teacher", "output", "data"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--validation-seconds", type=float, default=0)
    a = parser.parse_args()
    contract = verified_teacher(a.teacher)
    teacher_contract = contract
    if contract["protocol"] not in (CLIP_PROTOCOL, *LARGE_PROTOCOLS):
        raise ValueError("Random clips require the independent 512-case protocol")
    if contract["protocol"] in LARGE_PROTOCOLS:
        from .student_full_val import training_contract

        contract = training_contract(a.teacher, teacher_contract)
    if a.stage == "decide":
        decide(a.output, contract, a.round, a.validation_seconds)
        return
    device = configure(False, 3)
    torch.manual_seed(contract["clip_config"]["seed"])
    lock_model_run(a.output, teacher_contract, a.candidate, device)
    env = environment(device)
    atomic_json(a.output / "runtime" / "training_environment.json", env)
    stamp = dict(
        candidate=a.candidate,
        teacher=digest(contract),
        gpu=env["gpu"],
        torch=str(env["torch"]),
        cuda=env["cuda"],
        driver=env["driver"],
        cudnn=env["cudnn"],
        precision="FP32",
        revision=(a.output / "revision.txt").read_text().strip(),
    )
    model = StudentFlow(a.candidate, stable=True).to(device)
    if contract["protocol"] in LARGE_PROTOCOLS:
        from .student_full_cache import FullClipCorpus, calibrate

        with FullClipCorpus(a.teacher, contract) as corpus:
            telemetry = a.output / "runtime" / "cache_calibration.json"
            if not telemetry.is_file():
                atomic_json(
                    telemetry, calibrate(a.teacher, contract, corpus, model, device)
                )
            weight = train_round(model, corpus, a.output, device, a.round, stamp)
        return
    else:
        corpus = ClipCorpus(a.teacher, contract)
        weight = train_round(model, corpus, a.output, device, a.round, stamp)
    timed = a.output / "round_acquisition" / f"{a.round}.json"
    started = time.perf_counter()
    run_acquisition(
        model,
        a.teacher,
        a.output,
        contract,
        a.data,
        device,
        f"round-{a.round}",
        "develop",
        contract["learning_cases"],
        weight,
        (2,),
    )
    if not timed.is_file():
        atomic_json(timed, dict(seconds=time.perf_counter() - started))


if __name__ == "__main__":
    main()
