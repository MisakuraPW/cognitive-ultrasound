"""Frozen flow scoring probes and training of the two isolated diagnostic heads."""

import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .fast_belief.runner import configure, load, save
from .fast_belief.model import LinearResize
from .flow_attribution import (
    MODES,
    REFERENCE,
    SEED,
    angle_overlap,
    case_path,
    fold,
    rank_correlation,
    region_errors,
    validation_choice,
)
from .hybrid_bridge import Handoff, cold_features, frozen, rng_for, to_image
from .hybrid_contract import SEQUENCE_STEPS, case_file, cohort, rotation, sample, truth
from .preparation.common import atomic_json, atomic_npz, emit, read_json
from .provenance import sha256
from .sequence_belief import choose, crps, line_features


def npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def coarse_forecast(head, codes, depth):
    features = head(codes).transpose(-1, -2)
    return F.linear(features, depth).transpose(-1, -2).flatten(1, 2)


class DenseReadout(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.head = copy.deepcopy(model.line_head).requires_grad_(True)
        self.register_buffer("depth", model.depth_lift)
        self.angle = nn.Parameter(model.angle_lift.detach().clone())
        self.bias = nn.Parameter(torch.zeros(16, 112, device=self.angle.device))

    def forward(self, codes):
        b, k = codes.shape[:2]
        value = coarse_forecast(self.head, codes.flatten(0, 1), self.depth)
        return (F.linear(value, self.angle) + self.bias).reshape(b, k, 16, 112)


class TemporalHandoff(nn.Module):
    def __init__(self, channels=4):
        super().__init__()
        self.update = nn.Sequential(
            nn.Conv2d(3 * channels, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, channels, 3, padding=1),
        )
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, last, history):
        b, k, c, h, w = last.shape
        old, previous = history[:, 0], history[:, 1]
        context = torch.cat(
            (
                last,
                previous[:, None].expand_as(last) - old[:, None],
                last - previous[:, None],
            ),
            dim=2,
        )
        delta = self.update(context.reshape(b * k, 3 * c, h, w)).reshape(b, k, c, h, w)
        return delta, previous[:, None].expand_as(last)


def forecast(model, state, slot):
    z = state[:, :, slot]
    return model.forecast_lines(z.flatten(0, 1)).reshape(*z.shape[:2], 16, 112)


def dispersion(features):
    return features.var(1, unbiased=False).mean(1)


def pixel_entropy(images):
    pixels = images.squeeze(2)
    kernels = torch.exp(-(pixels[:, :, None] - pixels[:, None, :]).square() * 0.5)
    return -kernels.mean(1).log().mean(1).sum(1)


def decode(model, state, slot):
    return model.decode(state, slot, all_particles=True)


def update(model, history, y, mask, noise, steps=SEQUENCE_STEPS):
    source, condition = model.conditioned(y, mask, history, noise, False, True)
    return model.integrate(source, condition, steps)


def begin(model, bridge, cold, name, device):
    z, obs = cold_features(model, cold, device)
    rng = rng_for(device, name, "acquisition")
    state = bridge(z, obs, torch.randn(z.shape, device=device, generator=rng))
    return state, rng


def observation(y, mask, device):
    image = to_image(y[None], device)
    rows = torch.as_tensor(mask, device=device)
    return image, rows[None, None, None, :].expand_as(image)


@torch.no_grad()
def prefix_features(model, history, device):
    values = []
    context = None
    for i in range(3):
        cold = dict(
            valid=np.array([False, False, True]),
            mask=history["prefix_masks"][i],
            measurement=history["prefix_y"][i],
            resume_posterior_samples=history["prefix_posterior"][i],
        )
        z, context = cold_features(model, cold, device)
        values.append(z)
    past = torch.stack([v.mean(1) for v in values[:-1]], dim=1)
    return values[-1], context, past


def prefix_states(bridge, temporal, z, obs, past, rng):
    noise = torch.randn(z.shape, device=z.device, generator=rng)
    only = bridge(z, obs, noise)
    correction, previous = temporal(z, past)
    history = torch.stack(
        (
            previous.repeat_interleave(2, dim=1),
            only[:, :, 1],
            only[:, :, 2] + correction.repeat_interleave(2, dim=1),
        ),
        dim=2,
    )
    return only, history


@torch.no_grad()
def capture(case, group, data, output, prior, model, bridge, device, cap):
    h = npz(case_path(output, "common", group, case))
    cold = npz(case_file(prior / "cold", fold(group), case))
    frames = truth(data, fold(group), case, cap)
    state, rng = begin(model, bridge, cold, case, device)
    pick = list(h["indices"])
    codes, labels = [], []
    for t in range(1, pick[-1] + 1):
        y, mask = observation(h["measurement"][t], h["mask"][t], device)
        noise = torch.randn(state.shape, device=device, generator=rng)
        state = update(model, state, y, mask, noise)
        if t in pick:
            codes.append(state[:, :, 2].cpu())
            true = to_image(frames[t + 1 : t + 2], device)
            labels.append(
                ((line_features(true) - model.feature_mean) / model.feature_std).cpu()
            )
    z, obs, past = prefix_features(model, h, device)
    target = (
        line_features(to_image(frames[3:4], device)) - model.feature_mean
    ) / model.feature_std
    return (
        torch.cat(codes),
        torch.cat(labels),
        z.cpu(),
        obs.cpu(),
        past.cpu(),
        target.cpu(),
    )


def fit_heads(data, output, prior, plan, model, bridge, device):
    dst = output / "heads.pt"
    marker = output / "heads.json"
    dense, temporal = DenseReadout(model).to(device), TemporalHandoff(
        model.channels
    ).to(device)
    if marker.is_file():
        if read_json(marker)["sha256"] != sha256(dst):
            raise ValueError("Diagnostic head checkpoint hash differs")
        w = load(dst, device)
        dense.load_state_dict(w["dense"], strict=True)
        temporal.load_state_dict(w["temporal"], strict=True)
        return dense.eval(), temporal.eval()
    groups = {}
    for group in ("train", "develop"):
        packs = []
        for i, case in enumerate(plan["groups"][group]):
            f = case_path(output, "head_inputs", group, case, ".pt")
            if f.is_file():
                values = load(f)["values"]
            else:
                values = capture(
                    case,
                    group,
                    data,
                    output,
                    prior,
                    model,
                    bridge,
                    device,
                    plan["caps"][group],
                )
                f.parent.mkdir(parents=True, exist_ok=True)
                save(f, dict(values=values))
            packs.append(values)
            if i in (0, len(plan["groups"][group]) - 1) or (i + 1) % 10 == 0:
                emit(
                    "ATTRIBUTION_HEAD_DATA",
                    group=group,
                    cases=i + 1,
                    total=len(plan["groups"][group]),
                )
        groups[group] = tuple(torch.cat(v) for v in zip(*packs))
    history = {}
    for label, module, offsets in (
        ("dense", dense, (0, 1)),
        ("temporal", temporal, (2, 3, 4, 5)),
    ):
        opt = torch.optim.AdamW(module.parameters(), lr=3e-4)
        best = float("inf")
        curves = []
        for epoch in range(8):
            values = {}
            for group, x in groups.items():
                train = group == "train"
                n = len(x[offsets[0]])
                rng = rng_for("cpu", "head", label, epoch)
                order = torch.randperm(n, generator=rng) if train else torch.arange(n)
                errors = []
                for ids in order.split(16):
                    local = [x[k][ids].to(device) for k in offsets]
                    with torch.set_grad_enabled(train):
                        if label == "dense":
                            codes, target = local
                            predicted = module(codes)
                        else:
                            z, obs, past, target = local
                            _, context = prefix_states(
                                bridge,
                                module,
                                z,
                                obs,
                                past,
                                rng_for(device, "temporal", int(ids[0])),
                            )
                            predicted = forecast(model, context, 2)
                        loss = crps(predicted, target).mean()
                    if train:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(
                            module.parameters(), 1.0, error_if_nonfinite=True
                        )
                        opt.step()
                    errors.extend([float(loss.detach())] * len(ids))
                values[group] = float(np.mean(errors))
            curves.append(values)
            if not np.isfinite(values["develop"]):
                raise FloatingPointError(f"Nonfinite validation CRPS for {label}")
            if values["develop"] < best:
                best = values["develop"]
                weight = copy.deepcopy(module.state_dict())
            emit("ATTRIBUTION_HEAD_VALIDATION", head=label, epoch=epoch + 1, **values)
        module.load_state_dict(weight)
        history[label] = curves
    save(dst, dict(dense=dense.state_dict(), temporal=temporal.state_dict()))
    atomic_json(marker, dict(sha256=sha256(dst), validation=history))
    return dense.eval(), temporal.eval()


def flow_scores(model, dense, state):
    future = state[:, :, 2]
    raw = coarse_forecast(model.line_head, future.flatten(0, 1), model.depth_lift)
    raw = raw.reshape(*future.shape[:2], 16, 28)
    return dict(
        flow_future=dispersion(forecast(model, state, 2)),
        flow_current=dispersion(forecast(model, state, 1)),
        variance_first=F.linear(dispersion(raw), model.angle_lift),
        learned112=dispersion(dense(future)),
        decoded_entropy=pixel_entropy(decode(model, state, 2)),
    )


def score_for(model, dense, state, policy):
    if policy in ("flow_future", "flow_current"):
        return dispersion(forecast(model, state, 2 if policy == "flow_future" else 1))
    if policy == "learned112":
        return dispersion(dense(state[:, :, 2]))
    if policy == "decoded_entropy":
        return pixel_entropy(decode(model, state, 2))
    if policy == "variance_first":
        future = state[:, :, 2]
        raw = coarse_forecast(model.line_head, future.flatten(0, 1), model.depth_lift)
        return F.linear(
            dispersion(raw.reshape(*future.shape[:2], 16, 28)), model.angle_lift
        )
    raise ValueError(f"Unknown deployable diagnostic policy {policy}")


def calibration(samples, target):
    std = dispersion(samples).sqrt()[0].cpu().numpy()
    error = (samples.mean(1) - target).abs().mean(1)[0].cpu().numpy()
    subsets = np.array_split(np.argsort(std, kind="stable"), 4)
    pairs = samples.unflatten(1, (2, 2))
    return dict(
        rank=rank_correlation(std, error),
        bins=[
            dict(spread=float(std[s].mean()), error=float(error[s].mean()))
            for s in subsets
        ],
        within_parent=float(pairs.var(2, unbiased=False).mean()),
        between_parents=float(pairs.mean(2).var(1, unbiased=False).mean()),
        mean_feature_mae=float(error.mean()),
        feature_error=error.tolist(),
        spread=std.tolist(),
    )


@torch.no_grad()
def probe_case(model, bridge, dense, frames, h, cold, case, device):
    state, rng = begin(model, bridge, cold, case, device)
    actions, score_values, rows = [], [], []
    indices = h["indices"].tolist()
    for t in range(1, indices[-1] + 1):
        y, mask = observation(h["measurement"][t], h["mask"][t], device)
        noise = torch.randn(state.shape, device=device, generator=rng)
        before = state
        state = update(model, before, y, mask, noise)
        if t not in indices:
            continue
        j = indices.index(t)
        result = flow_scores(model, dense, state)
        particles = torch.as_tensor(
            h["snap_resume_posterior_samples"][j, ..., -1], device=device
        )[:, None]
        # Same official particles and raw 112-angle geometry for the score-only contrast.
        result["official_entropy"] = torch.as_tensor(
            h["official_entropy"][j : j + 1], device=device
        )
        result["official_features"] = dispersion(line_features(particles)[None])
        rotate = torch.as_tensor(rotation(cold["mask"], t + 1), device=device)
        selected = [choose(result[m])[0].cpu().numpy() for m in MODES[:-1]] + [
            rotate.cpu().numpy()
        ]
        score_values.append(np.stack([result[m][0].cpu().numpy() for m in MODES[:-1]]))
        actions.append(np.stack(selected))
        empty = update(
            model, before, torch.zeros_like(y), torch.zeros_like(mask), noise
        )
        alternative = update(
            model,
            before,
            y,
            mask,
            torch.randn(
                before.shape,
                device=device,
                generator=rng_for(device, case, t, "seed_alt"),
            ),
        )
        action_alt = (
            choose(dispersion(forecast(model, alternative, 2)))[0].cpu().numpy()
        )
        true = to_image(frames[t + 1 : t + 2], device)
        features = (line_features(true) - model.feature_mean) / model.feature_std
        raw = lambda m, s: np.moveaxis(
            decode(model, m, s).mean(1)[0].cpu().numpy(), 0, -1
        )
        regions = h["mask"][t]
        motion = float(np.abs(frames[t + 1] - frames[t]).mean())
        rows.append(
            dict(
                t=t,
                target=t + 1,
                motion=motion,
                overlap={
                    m: angle_overlap(a, selected[0]) for m, a in zip(MODES, selected)
                },
                native_entropy_overlap=angle_overlap(
                    selected[MODES.index("official_entropy")], h["native_next"][j]
                ),
                mod4={
                    m: float(np.isin(np.flatnonzero(a) % 4, [1, 2]).mean())
                    for m, a in zip(MODES, selected)
                },
                assimilation=dict(
                    prior=region_errors(frames[t], raw(before, 2), regions),
                    without=region_errors(frames[t], raw(empty, 1), regions),
                    with_measurement=region_errors(frames[t], raw(state, 1), regions),
                ),
                calibration=calibration(forecast(model, state, 2), features),
                seeds=dict(
                    jaccard=angle_overlap(selected[0], action_alt),
                    rank=rank_correlation(
                        result["flow_future"][0].cpu().numpy(),
                        dispersion(forecast(model, alternative, 2))[0].cpu().numpy(),
                    ),
                ),
            )
        )
    return (
        dict(
            indices=h["indices"],
            actions=np.stack(actions),
            scores=np.stack(score_values),
        ),
        rows,
    )


@torch.no_grad()
def closed_masks(
    model, bridge, dense, temporal, frames, h, cold, case, device, selected
):
    output = {}
    for arm in (
        "one_frame",
        "selected",
        "third_only",
        "three_history",
        "native_second",
    ):
        rng = rng_for(device, case, "acquisition")
        if arm in ("third_only", "three_history"):
            z, obs, past = prefix_features(model, h, device)
            third, full = prefix_states(bridge, temporal, z, obs, past, rng)
            state = third if arm == "third_only" else full
            masks = list(h["prefix_masks"])
        else:
            state, rng = begin(model, bridge, cold, case, device)
            masks = [cold["mask"]]
        policy = selected if arm == "selected" else "flow_future"
        action = choose(score_for(model, dense, state, policy))[0].cpu().numpy()
        if arm == "native_second":
            action = cold["next_mask"]
        for t in range(len(masks), len(frames)):
            masks.append(action)
            if t + 1 == len(frames):
                break
            y, mask = observation(sample(frames[t], action), action, device)
            noise = torch.randn(state.shape, device=device, generator=rng)
            state = update(model, state, y, mask, noise)
            scores = score_for(model, dense, state, policy)
            action = choose(scores)[0].cpu().numpy()
        output["mask_" + arm] = np.stack(masks)
    if not np.array_equal(
        output["mask_third_only"][:3], output["mask_three_history"][:3]
    ):
        raise AssertionError("Three-frame starts do not share the same measurements")
    return dict(**output, startup_s=h["prefix_seconds"])


def structural_probe(device):
    generator = np.random.default_rng(SEED)
    free = torch.as_tensor(
        generator.standard_normal((2048, 4, 16, 112), dtype=np.float32), device=device
    )
    raw = torch.as_tensor(
        generator.standard_normal((2048, 4, 16, 28), dtype=np.float32), device=device
    )
    lift = LinearResize(28, 112).matrix.to(device)
    scores = dict(
        iid112=dispersion(free),
        variance_first=F.linear(dispersion(raw), lift),
        interpolated_particles=dispersion(F.linear(raw, lift)),
    )
    return {
        k: float(np.isin(torch.where(choose(v))[1].cpu().numpy() % 4, [1, 2]).mean())
        for k, v in scores.items()
    }


def load_models(jobs, assets, out, device):
    start = time.perf_counter()
    lock = read_json(out / "lock.json")
    prior = jobs / f"casl-flow-handoff-{REFERENCE}"
    model, checksum = frozen(jobs, assets, cohort(), device)
    if any(sha256(prior / f) != v for f, v in lock["source"].items()):
        raise ValueError("Prior handoff or reference changed")
    handoff = read_json(prior / "handoff.json")
    if handoff["flow"] != checksum:
        raise ValueError("Handoff and frozen sequence weights differ")
    bridge = Handoff(model.channels).to(device)
    bridge.load_state_dict(load(prior / "handoff.pt", device)["model"], strict=True)
    return (
        lock,
        prior,
        model,
        bridge.requires_grad_(False).eval(),
        time.perf_counter() - start,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("probe", "close"))
    for key in ("data", "jobs", "assets", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    device = configure(False, 3)
    torch.manual_seed(SEED)
    lock, prior, model, bridge, _ = load_models(a.jobs, a.assets, a.output, device)
    plan = lock["protocol"]
    dense, temporal = fit_heads(a.data, a.output, prior, plan, model, bridge, device)
    if a.stage == "probe":
        atomic_json(a.output / "interpolation_probe.json", structural_probe(device))
        groups = ("develop", "confirm")
    else:
        winner = validation_choice(a.output, plan["groups"]["develop"])
        groups = ("confirm",)
    for group in groups:
        names = plan["groups"][group]
        for i, name in enumerate(names):
            f = case_path(
                a.output,
                "scores" if a.stage == "probe" else "closed_actions",
                group,
                name,
            )
            meta = case_path(a.output, "latent", group, name, ".json")
            if f.is_file() and (a.stage == "close" or meta.is_file()):
                continue
            h = npz(case_path(a.output, "common", group, name))
            cold = npz(case_file(prior / "cold", fold(group), name))
            frames = truth(a.data, fold(group), name)
            if a.stage == "probe":
                arrays, rows = probe_case(
                    model, bridge, dense, frames, h, cold, name, device
                )
                atomic_npz(f, **arrays)
                atomic_json(meta, dict(case=name, frames=len(frames), rows=rows))
            else:
                atomic_npz(
                    f,
                    **closed_masks(
                        model,
                        bridge,
                        dense,
                        temporal,
                        frames,
                        h,
                        cold,
                        name,
                        device,
                        winner,
                    ),
                )
            if i in (0, len(names) - 1) or (i + 1) % 5 == 0:
                emit(
                    "ATTRIBUTION_FLOW",
                    stage=a.stage,
                    group=group,
                    cases=i + 1,
                    total=len(names),
                )
