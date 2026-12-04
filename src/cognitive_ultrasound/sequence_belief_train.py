"""Truncated online training for the three-slot conditional flow."""
import hashlib
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from .acceleration_cohort import FOLDS
from .fast_belief.runner import checkpoint, load, restore, save
from .preparation.common import atomic_json, emit, read_frames, read_json
from .sequence_belief import PARTICLES, fixed_lines, line_features, observed
from .sequence_belief_eval import evaluate_case, sync
from .provenance import sha256


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "little") >> 1


def video(data, role, name, device, cap=64, random_seed=None):
    split = FOLDS[role]
    with h5py.File(data / split / name) as f:
        count = len(f["data/image"])
    if random_seed is not None:
        if count < cap:
            raise ValueError(f"Training video cannot supply {cap} continuous frames: {name}")
        start = int(np.random.default_rng(random_seed).integers(count - cap + 1))
    else:
        start = 0
        cap = min(cap, count)
    if cap < 3:
        raise ValueError(f"Video too short for a temporal evaluation: {name}")
    x = read_frames({"data_root": data}, split, name, cap, start)
    return torch.from_numpy(np.moveaxis(x, -1, 1).copy()).to(device)


@torch.no_grad()
def calibrate(model, data, names, device, seed):
    latent, measures = [], []
    # One deterministic representative frame per training video.
    for i in range(0, len(names), 8):
        frames = torch.stack([video(data, "train", n, device, 3, seed_for(seed, n))[1] for n in names[i:i+8]])
        z = model.codec.encoder(frames).double()
        y = line_features(frames).double()
        latent.append((z.mean((0, 2, 3)).cpu().numpy(), z.square().mean((0, 2, 3)).cpu().numpy(), len(z)))
        measures.append((y.mean((0, 2)).cpu().numpy(), y.square().mean((0, 2)).cpu().numpy(), len(y)))
    stats = {}
    for prefix, values in (("latent", latent), ("feature", measures)):
        m, q, counts = zip(*values)
        mean = np.average(m, axis=0, weights=counts)
        std = np.sqrt(np.maximum(np.average(q, axis=0, weights=counts) - mean ** 2, 1e-8))
        stats[prefix + "_mean"], stats[prefix + "_std"] = mean.tolist(), std.tolist()
    return stats


def apply_stats(model, stats):
    for key, value in stats.items():
        target = getattr(model, key)
        target.copy_(torch.as_tensor(value, device=target.device, dtype=target.dtype).reshape_as(target))


def train_batch(model, optimizer, clips, rng, active_clip, noise_clip, warm, grad_clip):
    batch, length = clips.shape[:2]
    device = clips.device
    frames = length - 1
    with torch.no_grad():
        latent = model.encode(clips.flatten(0, 1)).unflatten(0, (batch, length))
        feature_targets = (line_features(clips.flatten(0, 1)).unflatten(0, (batch, length))
                           - model.feature_mean) / model.feature_std
    history = None
    previous_action = fixed_lines(batch, device)
    optimizer.zero_grad(set_to_none=True)
    recorded = torch.zeros(2, device=device)
    for i in range(frames):
        offsets = torch.randint(112, (batch,), generator=rng, device=device)
        lines = torch.where(active_clip[:, None], previous_action, fixed_lines(batch, device, offsets))
        y, m = observed(clips[:, i], lines)
        noise = torch.randn((batch, PARTICLES, 3, model.channels, 28, 28), generator=rng, device=device)
        source, condition = model.conditioned(y, m, history, noise, noise_clip | (i == 0), i > 0)
        target = torch.stack((latent[:, max(i - 1, 0)], latent[:, i], latent[:, i + 1]), dim=1)
        target = target[:, None] * condition[-1]
        s = torch.rand((batch,), generator=rng, device=device)
        q = torch.lerp(source, target, s[:, None, None, None, None, None])
        prediction = model.field(q, s, condition)
        flow = F.mse_loss(prediction, target.expand_as(source) - source) * (3 / (2 if i == 0 else 3))
        head = F.mse_loss(model.forecast_lines(latent[:, i+1]), feature_targets[:, i+1])
        ((flow + head) / frames).backward()
        recorded += torch.stack((flow.detach(), head.detach()))
        if warm and i + 1 < frames:
            # Self-generated deployment history is deliberately stop-gradient.
            with torch.no_grad():
                history = model.integrate(source, condition, 4).detach()
                if bool(active_clip.any()):
                    previous_action = model.next_lines(history)[0]
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], grad_clip, error_if_nonfinite=True,
    )
    optimizer.step()
    sync(device)
    flow, head = (recorded / frames).tolist()
    return dict(flow=flow, head=head, grad=float(norm), target_frames=batch * frames,
                warm_history_frames=int((~noise_clip).sum()) * (frames - 1) if warm else 0,
                active_policy_frames=int(active_clip.sum()) * (frames - 1),
                particle_count=PARTICLES,
                rollout_nfe=4 * (frames - 1) if warm else 0, supervision_nfe=frames)


def validate(model, data, names, device, cap, seed, steps=4):
    model.eval()
    with torch.no_grad():
        return float(np.mean([
            evaluate_case(model, video(data, "development", n, device, cap), seed_for(seed, n),
                          "fixed", steps, full=False)["now"]["unobserved_mae"]
            for n in names
        ]))


def fit(model, data, cohort, output, identity, cfg, device):
    last, best, preheat = (output / filename for filename in ("last.pt", "best.pt", "preheat.pt"))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])
    state = dict(identity=identity, epoch=0, batch=0, updates=0, best=None, best_sha=None,
                 checks_without_gain=0, history=[], completed=False)
    if last.exists():
        payload = load(last, device)
        if payload["state"]["identity"] != identity:
            raise ValueError("Resume identity differs from the saved training state")
        state = restore(payload, model, optimizer)
    if state["completed"]:
        if not best.is_file() or sha256(best) != state["best_sha"]:
            raise ValueError("Selected checkpoint changed")
        return best

    frozen = {n: p.detach().clone() for n, p in model.codec.state_dict().items()}
    train_names = cohort["cases"]["train"]
    validate_names = cohort["cases"]["development"][:cfg["select_cases"]]
    batches = len(train_names) // cfg["batch"]
    if batches * cfg["batch"] != len(train_names):
        raise ValueError("Locked cohort must partition into equal effective batches")
    for epoch in range(state["epoch"], cfg["epochs"]):
        warm = epoch >= cfg["preheat_epochs"]
        order = np.random.default_rng(seed_for(cfg["seed"], epoch)).permutation(len(train_names))
        emit("SEQ_FLOW_EPOCH", epoch=epoch + 1, warm=warm, batches=batches, start=state["batch"])
        model.train()
        model.codec.eval()
        for b in range(state["batch"], batches):
            begun = time.perf_counter()
            positions = np.arange(b*cfg["batch"], (b+1)*cfg["batch"])
            names = [train_names[i] for i in order[positions]]
            clip = torch.stack([video(data, "train", n, device, cfg["frames"] + 1,
                                      seed_for(cfg["seed"], epoch, n)) for n in names])
            rng = torch.Generator(device=device).manual_seed(seed_for(cfg["seed"], epoch, b))
            active = torch.as_tensor((positions + epoch) % 2 == 0 if warm else positions < 0, device=device)
            reset = torch.as_tensor((positions + epoch) % len(train_names) < len(train_names) // 5
                                    if warm else positions >= 0, device=device)
            values = train_batch(model, optimizer, clip, rng, active, reset, warm, cfg["grad_clip"])
            state["updates"] += 1
            state["batch"] = b + 1
            record = dict(epoch=epoch+1, batch=b+1, update=state["updates"],
                          elapsed_s=time.perf_counter()-begun, **values)
            atomic_json(output / "updates" / f"{state['updates']:06}.json", record)
            if state["updates"] % cfg["checkpoint_every"] == 0 or b == batches - 1:
                save(last, checkpoint(model, optimizer, state))
                emit("SEQ_FLOW_UPDATE", **record)
        if any(not torch.equal(value, frozen[name]) for name, value in model.codec.state_dict().items()):
            raise AssertionError("Frozen codec changed")
        if epoch + 1 == cfg["preheat_epochs"]:
            save(preheat, checkpoint(model, optimizer, state))
        if warm and ((epoch + 1) % cfg["validate_every"] == 0 or epoch + 1 == cfg["epochs"]):
            started = time.perf_counter()
            score = validate(model, data, validate_names, device, cohort["frames"], cfg["seed"])
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite validation metric")
            duration = time.perf_counter() - started
            improves = state["best"] is None or score < state["best"]
            state["history"].append(dict(epoch=epoch+1, cases=len(validate_names), mae=score, seconds=duration))
            if improves:
                state["best"], state["checks_without_gain"] = score, 0
                save(best, checkpoint(model, optimizer, state))
                state["best_sha"] = sha256(best)
            else:
                state["checks_without_gain"] += 1
            sample = read_json(output / "updates" / f"{state['updates']:06}.json")
            emit("SEQ_FLOW_VALIDATION", score=score, best=improves, seconds=duration,
                 rough_remaining_train_s=sample["elapsed_s"] * (cfg["epochs"]-epoch-1) * batches)
        state["epoch"], state["batch"] = epoch + 1, 0
        state["completed"] = (state["epoch"] >= cfg["epochs"] or
                              state["checks_without_gain"] >= cfg["patience"])
        save(last, checkpoint(model, optimizer, state))
        atomic_json(output / "validation.json", state["history"])
        if state["completed"]:
            break
    if not best.is_file() or sha256(best) != state["best_sha"]:
        raise ValueError("Training finished without a verified warm-stage selection")
    return best
