"""Random case clips, bounded recurrent training, and measured closed-loop early stopping."""

import argparse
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
    FULL_PROTOCOL,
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


def train_round(model, corpus, output, device, stage, stamp):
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
    if not previous <= state["updates"] <= target:
        raise ValueError("Stages must be trained in order")
    if previous and not (output / "validation" / f"{stage - 1}.json").is_file():
        raise ValueError("Previous validation decision is missing")
    if state["updates"] == previous:
        state["interval_updates"] = 0
        state["interval_losses"] = [0.0] * 5
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    for update in range(state["updates"], target):
        started = time.perf_counter()
        losses = update_model(model, optimizer, corpus, update, device)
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
        if state["updates"] % CHECKPOINT_INTERVAL == 0 or state["updates"] == target:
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


def decide(output, contract, stage, validation_seconds):
    marker = output / "validation" / f"{stage}.json"
    train = read_json(output / "round_training" / f"{stage}.json")
    names = contract["learning_cases"]
    rows = []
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
        rows.append(replay)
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
    previous = [
        read_json(output / "validation" / f"{i}.json")["result"]
        for i in range(1, stage)
    ]
    history = previous + [current]
    chosen, stale, stop = stop_decision(history, contract["clip_config"])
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
            ),
        )
        atomic_json(
            output / "selected.json",
            dict(
                milestone=chosen,
                curve=history,
                checkpoint_sha256=best["checkpoint_sha256"],
                stop=stop,
            ),
        )
    atomic_json(
        marker,
        dict(result=current, selected_round=chosen, stale_validations=stale, stop=stop),
    )
    emit(
        "STUDENT_CLIP_VALIDATION",
        stage=stage,
        best_round=chosen,
        stale=stale,
        stop=stop,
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
    if contract["protocol"] not in (CLIP_PROTOCOL, FULL_PROTOCOL):
        raise ValueError("Random clips require the independent 512-case protocol")
    if a.stage == "decide":
        decide(a.output, contract, a.round, a.validation_seconds)
        return
    device = configure(False, 3)
    torch.manual_seed(contract["clip_config"]["seed"])
    lock_model_run(a.output, contract, a.candidate, device)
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
    if contract["protocol"] == FULL_PROTOCOL:
        from .student_full_cache import FullClipCorpus, calibrate

        with FullClipCorpus(a.teacher, contract) as corpus:
            telemetry = a.output / "runtime" / "cache_calibration.json"
            if not telemetry.is_file():
                atomic_json(
                    telemetry, calibrate(a.teacher, contract, corpus, model, device)
                )
            weight = train_round(model, corpus, a.output, device, a.round, stamp)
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
