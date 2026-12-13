"""Causal second-stage adaptation of the selected 1024-video A-large field."""

from pathlib import Path
import time
import sys
import numpy as np
import torch
from torch import nn
from .belief_lock import locked, bind, TEACHER, WEIGHT, VAL
from .fast_belief.runner import configure, load, environment
from .sequence_belief import crps
from .student_flow import StudentFlow, depth_chart, to_chart, to_tokens, match_set
from .student_clips import training_noise, train_round, decide
from .student_full_cache import FullClipCorpus
from .student_full_val import training_contract
from .student_protocol import frames_for, artifact, committed
from .student_train import run_acquisition
from .preparation.common import read_json, atomic_json, digest
from .provenance import sha256
from .speedbench import fingerprint

EPOCHS = 12
KINDS = ("f1", "f2", "m7")


def config(c):
    cfg = dict(
        c["clip_config"],
        train_cases=1024,
        validation_cases=100,
        batch=8,
        microbatch=8,
        warmup=4,
        supervised=8,
        max_epochs=EPOCHS,
        minimum_validations=5,
        learning_rate=5e-5,
        min_learning_rate=1.25e-5,
        lr_plateau_patience=2,
        patience=3,
        lr_factor=0.5,
        min_psnr_improvement_db=0.015,
        max_updates=512 * EPOCHS,
        snapshot_interval=512,
        snapshots_per_epoch=1,
    )
    if cfg["validation_interval"] != 512 or cfg["updates_per_epoch"] != 512:
        raise ValueError("Incorrect case exposure")
    return cfg


class Adapted(StudentFlow):
    def __init__(self, kind, prior):
        if kind not in KINDS:
            raise ValueError(kind)
        super().__init__("a-large", stable=True)
        self.load_state_dict(prior, strict=True)
        self.kind = kind
        self.score_features.requires_grad_(False)
        if kind == "f2":
            # One shared same-depth angular kernel. Integrate as a velocity, never also shift the source.
            self.local = nn.Conv2d(1, 1, (1, 9), padding=(0, 4), bias=False)
            nn.init.zeros_(self.local.weight)
        if kind == "m7":
            self.deterministic = True
            # A direct conditional moment-to-ensemble map. No random path or integration.
            self.register_buffer(
                "nodes", torch.tensor([-1.34, -0.45, 0.45, 1.34]).view(1, 4, 1, 1)
            )

    def initialize(self, pair, mask, measurement, eps):
        if self.kind != "m7":
            return super().initialize(pair, mask, measurement, eps)
        p = to_tokens(
            depth_chart(torch.where(mask[:, None, None], measurement[:, None], pair)),
            self.layout,
        )
        return p.mean(1, keepdim=True) + self.nodes * p.std(
            1, unbiased=False, keepdim=True
        )

    def context(self, measurement, mask, history):
        base = super().context(measurement, mask, history)
        if self.kind != "f2":
            return base
        mean = to_chart(history.mean(1), self.layout)
        e = torch.where(mask[:, None], depth_chart(measurement) - mean, 0.0)
        # Limit per-frame forcing. The unconstrained one-step LS kernel
        # proved unstable when recursed on complete cached trajectories.
        update = to_tokens(.25 * torch.tanh(4 * self.local(e[:, None])), self.layout)
        return base, update

    def field(self, state, clock, context):
        if self.kind != "f2":
            return super().field(state, clock, context)
        base, update = context
        return super().field(state, clock, base) + update

    def advance(self, history, measurement, mask, eps, steps):
        if self.kind != "m7":
            return super().advance(history, measurement, mask, eps, steps)
        mean = history.mean(1, keepdim=True)
        spread = history.std(1, unbiased=False, keepdim=True)
        x = mean + self.nodes * (spread + 0.035)
        _, obs = self.context(measurement, mask, history)
        b, k, n, _ = x.shape
        raw = self.velocity(
            x.flatten(0, 1),
            history.flatten(0, 1),
            obs.repeat_interleave(k, 0),
            x.new_zeros((b * k, n, 1)),
        ).reshape_as(x)
        return 0.5 * history + 2 * torch.tanh(raw / 2)


class Corpus(FullClipCorpus):
    def __init__(self, teacher, contract, data):
        super().__init__(teacher, contract)
        self.data = data
        self.files = contract["files"]
        self.checked = set()

    def plan(self, update):
        plan = super().plan(update)
        # First pass of each pool starts at a real cold frame, the other three at random anchors.
        return [(n, 0) for n, _ in plan] if update % 64 < 16 else plan

    def decode(self, name):
        if name not in self.checked:
            if fingerprint(self.data / "train" / name) != self.files[name][
                "file"
            ] or not committed(artifact(self.teacher, "teacher", "train", name)):
                raise ValueError("Source or teacher receipt changed")
            self.checked.add(name)
        return super().decode(name)

    def examples(self, plan, device):
        # Read the complete truth only into the offline simulator/loss, never into model.context.
        clips = [
            frames_for(self.data, "train", n)[i : i + self.length, ..., 0]
            for n, i in plan
        ]
        frames = torch.as_tensor(np.stack(clips, axis=1), device=device)
        batch = self.batch(plan, device)
        if not torch.equal(torch.where(batch[1][:, :, None], frames, 0.0), batch[0]):
            raise ValueError("Video/teacher measurement mismatch")
        return frames, batch


def reveal(model, state, frame):
    with torch.no_grad():
        m = model.action(state.detach())
        return torch.where(m[:, None], frame, 0.0), m


def anchor_loss(model, first, batch, eps):
    # Independent teacher action, never injected into the policy's rollout.
    y, m, pair, raw = batch
    state = model.advance(first, y[1], m[1], eps, 2)
    chart = to_chart(state, model.layout)
    teacher = depth_chart(pair[1])
    goal = match_set(chart.detach(), teacher)

    def norm(p):
        p = p.clamp_min(0) + 1e-5
        return p / p.sum(-1, keepdim=True)

    kl = nn.functional.kl_div(
        norm(model.scores(state)).log(), norm(raw[1]), reduction="batchmean"
    )
    return (chart - goal).abs().mean() + 0.25 * kl


def trajectory_loss(model, frames, batch, noise, warmup):
    measured, mask, pair, _ = batch
    eps0, eps, _ = noise
    state = model.initialize(pair[0], mask[0], measured[0], eps0)
    anchor = anchor_loss(model, state, batch, to_tokens(eps[0], model.layout))
    truth = depth_chart(frames)
    with torch.no_grad():
        for t in range(1, warmup + 1):
            y, m = reveal(model, state, frames[t])
            state = model.advance(state, y, m, to_tokens(eps[t - 1], model.layout), 2)
    losses = []
    for t in range(warmup + 1, len(frames)):
        y, m = reveal(model, state, frames[t])
        old = to_chart(state, model.layout).mean(1)
        state = model.advance(state, y, m, to_tokens(eps[t - 1], model.layout), 2)
        z = to_chart(state, model.layout)
        mu = z.mean(1)
        error = (mu - truth[t]).abs()
        free = (error * (~m[:, None])).mean() * 112 / 98
        observed = (error * m[:, None]).mean() * 8
        temporal = ((mu - old) - (truth[t] - truth[t - 1])).abs().mean()
        proper = (crps(z, truth[t]) * (~m[:, None])).mean() * 112 / 98
        losses.append(torch.stack((free, observed, temporal, proper)))
    terms = torch.stack(losses).mean(0)
    total = terms @ terms.new_tensor([1.0, 0.5, 0.25, 0.5]) + 0.15 * anchor
    return torch.cat([total[None], terms])


def update(model, optimizer, corpus, index, device):
    cfg = corpus.config
    plan = corpus.plan(index)
    corpus.prefetch(index + 1)
    frames, batch = corpus.examples(plan, device)
    noise = training_noise(cfg, index, device)
    optimizer.zero_grad(set_to_none=True)
    loss = trajectory_loss(model, frames, batch, noise, cfg["warmup"])
    if not torch.isfinite(loss).all():
        raise FloatingPointError(f"Invalid loss at {index}")
    loss[0].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach().tolist()


def locked_weight(out, v):
    receipt = read_json(out / "selected.json")
    rows = receipt["curve"]
    best = max(rows, key=lambda r: r["quality"]["all"]["psnr"])
    if (
        receipt["milestone"] != best["stage"]
        or sha256(out / "selected.pt") != best["checkpoint_sha256"]
        or receipt["checkpoint_sha256"] != best["checkpoint_sha256"]
        or not 5 <= len(rows) <= EPOCHS
        or any(
            r["validation_identity"] != VAL
            or r["cases"] != 100
            or r["validation_frames"] != v["frames"]
            or r["validation_warm_steps"] != 4
            or r["updates"] != 512 * i
            for i, r in enumerate(rows, 1)
        )
    ):
        raise ValueError("Invalid validation choice")
    return out / "selected.pt"


def main(stage, kind, out, data, epoch, seconds):
    teacher, base, contract, val = locked(out, data)
    c = training_contract(teacher, contract)
    cfg = c["clip_config"] = config(c)
    device = configure(False, 3)
    gpu = environment(device)["gpu"]
    model = Adapted(kind, load(base / "selected.pt")["model"]).to(device)
    stamp = dict(
        teacher=TEACHER,
        validation=VAL,
        initial=WEIGHT,
        candidate=kind,
        gpu=gpu,
        revision=(out / "revision.txt").read_text().strip(),
        config=cfg,
        torch=str(torch.__version__),
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        transition="one deterministic pass" if kind == "m7" else "Euler 2 NFE",
    )
    bind(out, stamp)
    if stage == "train":
        with Corpus(teacher, c, data) as corpus:
            weight = train_round(
                model, corpus, out, device, epoch, stamp, update_fn=update
            )
        start = time.perf_counter()
        run_acquisition(
            model,
            teacher,
            out,
            contract,
            data,
            device,
            f"round-{epoch}",
            "validation",
            val["cases"],
            weight,
            (2,),
            validation=val,
        )
        atomic_json(
            out / "round_acquisition" / f"{epoch}.json",
            dict(seconds=time.perf_counter() - start),
        )
    elif stage == "decide":
        decide(out, c, epoch, seconds)
    elif stage == "test":
        weight = locked_weight(out, val)
        run_acquisition(
            model,
            teacher,
            out,
            contract,
            data,
            device,
            "test",
            "test",
            contract["groups"]["test"],
            weight,
            (2,),
        )
        from .belief_probe import run

        run(model.eval(), out, data, device, kind)
    elif stage == "report":
        from .belief_result import report

        report(out, base, contract, val, sha256(locked_weight(out, val)), gpu)
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main(
        sys.argv[1],
        sys.argv[2],
        Path(sys.argv[3]),
        Path(sys.argv[4]),
        int(sys.argv[5]),
        float(sys.argv[6]),
    )
