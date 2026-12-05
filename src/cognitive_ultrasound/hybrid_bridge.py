"""Frozen sequence flow with a trainable CASL cold-posterior handoff."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .fast_belief.runner import configure, load, save
from .hybrid_contract import (
    FLOW_JOB, PILOT_CASES, PILOT_FRAMES, SEQUENCE_STEPS, case_file, cohort, sample, truth,
)
from .preparation.common import atomic_json, atomic_npz, emit, read_json
from .provenance import sha256
from .sequence_belief import crps, line_features
from .sequence_belief_train import seed_for
from .sequence_drift import EchoDriftFlow

SEED = 20261206


class Handoff(nn.Module):
    def __init__(self, channels=4):
        super().__init__()
        self.predict = nn.Sequential(nn.Conv2d(2*channels, 32, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(32, channels, 3, padding=1))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)
        self.log_scale = nn.Parameter(torch.full((1, channels, 1, 1), -3.0))

    def forward(self, parents, measurement_features, noise):
        b, k, c, h, w = parents.shape
        context = measurement_features[:, None].expand_as(parents)
        delta = self.predict(torch.cat((parents, context), dim=2).reshape(b*k, 2*c, h, w))
        future = parents + delta.reshape_as(parents)
        # Two antithetic descendants per CASL parent preserve each parent's mean.
        perturbation = noise * self.log_scale.exp().clamp(max=0.5)
        children = torch.stack((future+perturbation, future-perturbation), dim=2).flatten(1, 2)
        now = parents.repeat_interleave(2, dim=1)
        return torch.stack((torch.zeros_like(now), now, children), dim=2)


def frozen(jobs, assets, locked, device):
    folder = jobs / f"drift-residual-1909345-1909346-{FLOW_JOB}"
    manifest = read_json(folder / "manifest.json")
    receipt = read_json(folder / "complete.json")
    selected = read_json(folder / "candidate.json")
    weight = folder / "transfer_best.pt"
    if (manifest["cohort"] != locked or selected["arm"] != "residual" or
            selected["family"] != "echo" or sha256(weight) != receipt["checkpoint_sha256"]
            or selected["sha256"] != receipt["checkpoint_sha256"]
            or sha256(folder / "summary.json") != receipt["summary_sha256"]):
        raise ValueError("Wrong residual checkpoint, cohort, or provenance receipt")
    if not (assets / "ready").is_file() or any(sha256(assets / name) != checksum
                                               for name, checksum in manifest["assets"].items()):
        raise ValueError("Echo backbone/codec assets no longer match the residual run")
    model = EchoDriftFlow(assets, pretrained=False)
    model.set_correction("residual")
    model.load_state_dict(load(weight)["model"], strict=True)
    return model.requires_grad_(False).eval().to(device), receipt["checkpoint_sha256"]


def to_image(value, device):
    return torch.as_tensor(np.moveaxis(value, -1, -3).copy(), device=device)


@torch.no_grad()
def cold_features(model, cold, device):
    if not np.array_equal(cold["valid"], [False, False, True]):
        raise ValueError("First frame must have one valid CASL slot")
    mask = cold["mask"].astype(bool)
    measured = cold["measurement"]
    raw = cold["resume_posterior_samples"][..., 2, None]
    if raw.shape != (2, 112, 112, 1) or not np.isfinite(raw).all():
        raise ValueError("Invalid two-particle CASL cold posterior")
    # Both public and local paths use projection at the observed columns here.
    images = np.where(mask[None, None, :, None], measured[None], raw)
    images = np.clip(images, -1, 1).astype(np.float32)
    z = model.encode(to_image(images, device))[None]
    sparse = np.where(mask[None, :, None], measured, 0).astype(np.float32)
    return z, model.encode(to_image(sparse[None], device))


def rng_for(device, *parts):
    return torch.Generator(device=device).manual_seed(seed_for(SEED, *parts))


def train_cache(model, data, output, role, names, device):
    packed = []
    for i, name in enumerate(names):
        with np.load(case_file(output / "cold", role, name), allow_pickle=False) as cold:
            z, obs = cold_features(model, cold, device)
        next_frame = to_image(truth(data, role, name, 2)[1:2], device)
        latent = model.encode(next_frame)
        target = (line_features(next_frame) - model.feature_mean) / model.feature_std
        packed.append(tuple(v.cpu() for v in (z, obs, latent, target)))
        if i == 0 or (i+1) % 128 == 0 or i+1 == len(names):
            emit("HYBRID_ENCODE", role=role, cases=i+1, total=len(names))
    return tuple(torch.cat(fields) for fields in zip(*packed))


def loss(model, bridge, batch, noise):
    z, context, target, features = batch
    future = bridge(z, context, noise)[:, :, 2]
    lines = model.forecast_lines(future.flatten(0, 1)).unflatten(0, future.shape[:2])
    return crps(lines, features).mean(), F.smooth_l1_loss(future.mean(1), target)


def fit(model, bridge, data, locked, output, checksum, device):
    path = output / "handoff.pt"
    if (output / "handoff.json").is_file():
        receipt = read_json(output / "handoff.json")
        if receipt["flow"] != checksum or receipt["cohort"] != locked["identity"] or (
            receipt["sha256"] != sha256(path)
        ):
            raise ValueError("Handoff checkpoint does not match the locked run")
        bridge.load_state_dict(load(path, device)["model"], strict=True)
        emit("HYBRID_HANDOFF_REUSED", epoch=receipt["selected_epoch"], sha256=receipt["sha256"])
        return
    training, validation = [train_cache(model, data, output, role, locked["cases"][role], device)
                            for role in ("train", "development")]
    opt = torch.optim.AdamW(bridge.parameters(), lr=0.002)
    scores = []
    best = float("inf")
    for epoch in range(12):
        bridge.train()
        order = torch.randperm(len(training[0]), generator=rng_for("cpu", "order", epoch))
        for ids in order.split(16):
            x = [v[ids].to(device) for v in training]
            noise = torch.randn(x[0].shape, generator=rng_for(device, epoch, int(ids[0])), device=device)
            distribution, latent = loss(model, bridge, x, noise)
            opt.zero_grad(set_to_none=True)
            (distribution + 0.1 * latent).backward()
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        bridge.eval()
        with torch.no_grad():
            values = []
            for ids in torch.arange(len(validation[0])).split(16):
                x = [v[ids].to(device) for v in validation]
                noise = torch.randn(x[0].shape, generator=rng_for(device, "val", int(ids[0])), device=device)
                values.append(float(loss(model, bridge, x, noise)[0]))
        value = float(np.mean(values))
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite handoff validation score")
        scores.append(value)
        emit("HYBRID_HANDOFF_VALIDATION", epoch=epoch+1, line_crps=value)
        if value < best:
            best = value
            best_epoch = epoch+1
            save(output / "handoff_selected.pt", dict(model=bridge.state_dict()))
    bridge.load_state_dict(load(output / "handoff_selected.pt", device)["model"], strict=True)
    # The receipt is the commit marker. A partial write with no receipt is rejected.
    save(path, dict(model=bridge.state_dict()))
    atomic_json(output / "handoff.json", dict(flow=checksum, cohort=locked["identity"],
                sha256=sha256(path), validation=scores, selected_epoch=best_epoch,
                train=len(training[0]), development=len(validation[0])))


@torch.inference_mode()
def acquire(model, bridge, frames, cold, name, device):
    start = time.perf_counter()
    z, obs = cold_features(model, cold, device)
    rng = rng_for(device, name, "acquisition")
    history = bridge(z, obs, torch.randn(z.shape, generator=rng, device=device))
    action_tensor = model.next_lines(history)[0]
    action = action_tensor[0].cpu().numpy()
    handoff_time = time.perf_counter() - start
    masks = np.empty((len(frames), 112), dtype=bool)
    measurements = np.empty_like(frames)
    timings = np.zeros(len(frames)-1)
    masks[0], measurements[0] = cold["mask"], cold["measurement"]
    if not np.array_equal(sample(frames[0], masks[0]), measurements[0]):
        raise ValueError("Cold measurements do not match locked first-frame columns")
    for i in range(1, len(frames)):
        masks[i] = action
        measurements[i] = sample(frames[i], action)
        t0 = time.perf_counter()
        measured = to_image(measurements[i:i+1], device)
        mask = action_tensor[:, None, None, :].expand_as(measured)
        noise = torch.randn(history.shape, generator=rng, device=device)
        source, condition = model.conditioned(measured, mask, history, noise, False, True)
        history = model.integrate(source, condition, SEQUENCE_STEPS)
        if i+1 < len(frames):
            action_tensor = model.next_lines(history)[0]
            action = action_tensor[0].cpu().numpy()
        elif device.type == "cuda":
            torch.cuda.synchronize(device)
        timings[i-1] = time.perf_counter() - t0
    if not torch.isfinite(history).all() or not np.all(masks.sum(1) == 14):
        raise FloatingPointError("Invalid final latent state or acquisition")
    return dict(mask=masks, measurement=measurements, action_seconds=timings[:-1],
                last_update_s=timings[-1], handoff_s=handoff_time,
                seed=seed_for(SEED, name, "acquisition"), casl_seed=cold["seed"])


def acquire_case(model, bridge, frames, cold_path, name, device, *, audit):
    with np.load(cold_path, allow_pickle=False) as cold:
        value = acquire(model, bridge, frames, cold, name, device)
        if audit:
            # Perturb unmeasured pixels while holding the cold state and random seed fixed.
            changed = np.where(value["mask"][:, None, :, None], frames, -frames)
            again = acquire(model, bridge, changed, cold, name, device)
            if not all(np.array_equal(again[k], value[k]) for k in ("mask", "measurement")):
                raise AssertionError("Acquisition depended on an unacquired pixel")
    return value


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fit-pilot", "acquire"))
    for key in ("data", "jobs", "assets", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    device = configure(False, 3)
    torch.manual_seed(SEED)
    locked = cohort()
    model, checksum = frozen(a.jobs, a.assets, locked, device)
    bridge = Handoff(model.channels).to(device)
    fit(model, bridge, a.data, locked, a.output, checksum, device)
    bridge.eval()
    role = "development" if a.stage == "fit-pilot" else "test"
    names = locked["cases"][role][:PILOT_CASES] if role == "development" else locked["cases"][role]
    for i, name in enumerate(names):
        path = case_file(a.output / "acquired", role, name)
        if path.is_file():
            continue
        frames = truth(a.data, role, name, PILOT_FRAMES if role == "development" else 64)
        value = acquire_case(model, bridge, frames, case_file(a.output / "cold", role, name),
                             name, device, audit=role == "development")
        atomic_npz(path, **value)
        if i == 0 or (i+1) % 16 == 0 or i+1 == len(names):
            emit("HYBRID_ACQUIRED", role=role, completed=i+1, total=len(names))


if __name__ == "__main__":
    main()
