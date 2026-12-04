"""Common-budget adapter training and truncated long-rollout continuation."""
import time

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as recompute

from .acceleration_cohort import FOLDS
from .fast_belief.runner import checkpoint, load, restore, save
from .preparation.common import atomic_json, emit
from .provenance import sha256
from .sequence_belief import PARTICLES, fixed_lines, line_features, observed
from .sequence_belief_eval import sync
from .sequence_belief_train import seed_for, validate, video
from .sequence_drift import decode_endpoint


def update_field(model, state, time, condition, save_memory):
    if save_memory:
        return recompute(model.field, state, time, condition, use_reentrant=False)
    return model.field(state, time, condition)


def differentiable_rollout(model, source, condition, steps):
    state = source
    for i in range(steps):
        clock = state.new_full((state.shape[0],), i/steps)
        state = state + update_field(model, state, clock, condition, True) / steps
    return state


def objective(model, clip, optimizer, rng, *, steps, allow_reset, multi_step, active):
    # Keep eight supervised frames for all arms, regardless of prefix length.
    n = len(clip) - 1
    first = max(0, n - 8)
    device = clip.device
    with torch.no_grad():
        latent = model.encode(clip[max(0, first-1):])
        features = (line_features(clip[first+1:]) - model.feature_mean) / model.feature_std
    history = None
    action = fixed_lines(1, device)
    accumulated = torch.zeros(3, device=device)
    terminal_loss = None
    optimizer.zero_grad(set_to_none=True)
    for i in range(n):
        if not active:
            offset = torch.randint(112, (1,), generator=rng, device=device)
            action = fixed_lines(1, device, offset)
        y, mask = observed(clip[i:i+1], action)
        noise = torch.randn((1, PARTICLES, 3, model.channels, 28, 28), generator=rng, device=device)
        reset = i == 0 or allow_reset
        if i < first:
            with torch.no_grad():
                source, condition = model.conditioned(y, mask, history, noise, reset, i > 0)
                history = model.integrate(source, condition, steps)
                if active:
                    action = model.next_lines(history)[0]
            continue

        source, condition = model.conditioned(y, mask, history, noise, reset, i > 0)
        j = i - max(0, first - 1)
        target = torch.stack((latent[max(j-1, 0)], latent[j], latent[j+1]))[None, None]
        target = target * condition[-1]
        s = torch.rand((1,), generator=rng, device=device)
        q = torch.lerp(source, target, s.reshape(1, 1, 1, 1, 1, 1))
        velocity = update_field(model, q, s, condition, multi_step)
        flow = F.mse_loss(velocity, (target.expand_as(source) - source).detach())
        flow = flow * (1.5 if i == 0 else 1.0)
        head = F.mse_loss(model.forecast_lines(latent[j+1:j+2]), features[i-first:i-first+1])
        endpoint = flow.new_zeros(())
        if multi_step:
            history = differentiable_rollout(model, source, condition, steps)
        if i == n-1:
            # Only endpoint images enter the loss. Codec parameters stay frozen.
            endpoint_state = history if multi_step else q + (
                1-s.reshape(1, 1, 1, 1, 1, 1)
            ) * velocity
            prediction = recompute(decode_endpoint, model, endpoint_state, use_reentrant=False)
            error = (prediction - clip[i:i+1]).abs()
            endpoint = error[~mask].mean() + 0.5 * error[mask].mean()
        loss = (flow + head) / (n-first) + endpoint * 0.5
        if multi_step:
            terminal_loss = loss if terminal_loss is None else terminal_loss + loss
        else:
            loss.backward()
        accumulated += torch.stack((flow.detach(), head.detach(), endpoint.detach()))
        if i < n-1:
            with torch.no_grad():
                if not multi_step:
                    history = model.integrate(source, condition, steps)
                if active:
                    action = model.next_lines(history)[0]
    if terminal_loss is not None:
        terminal_loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True,
    )
    optimizer.step()
    sync(device)
    flow, head, endpoint = accumulated.tolist()
    return dict(flow=flow/(n-first), head=head/(n-first), endpoint=endpoint,
                grad_norm=float(norm), frames=n, prefix_frames=first, gradient_frames=n-first)


def train(model, data, cohort, output, identity, cfg, device, *, arm, steps):
    last, best = output / "transfer_last.pt", output / "transfer_best.pt"
    state = dict(identity=identity, update=0, selected=None, best_sha=None, validation=[])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])
    if last.is_file():
        payload = load(last, device)
        if payload["state"]["identity"] != identity:
            raise ValueError("Resume identity differs")
        state = restore(payload, model, optimizer)
    names = cohort["cases"]["train"]
    order = np.random.default_rng(cfg["seed"]).permutation(len(names))
    valid = cohort["cases"]["development"][:cfg["selection_cases"]]
    total = min(cfg["updates"], len(names))
    is_start = arm in ("pretrained", "random")
    frozen = {k: v.clone() for k, v in model.codec.state_dict().items()}
    for index in range(state["update"], total):
        started = time.perf_counter()
        model.train()
        model.codec.eval()
        name = names[order[index]]
        length = (16, 32, 64)[index % 3] if arm in ("long", "combined") else 8
        with h5py.File(data / FOLDS["train"] / name) as f:
            length = min(length, len(f["data/image"])-1)
        if length < 8:
            raise ValueError(f"Short training video: {name}")
        sample = video(data, "train", name, device, length+1, seed_for(cfg["seed"], name))
        update_rng = torch.Generator(device=device).manual_seed(seed_for(cfg["seed"], index))
        report = objective(model, sample, optimizer, update_rng, steps=steps,
                           allow_reset=(index % 5 == 0),
                           multi_step=(not is_start),
                           active=(not is_start or index % 2 == 0))
        state["update"] = index+1
        if (index+1) % cfg["validate_every"] == 0 or index+1 == total:
            value = validate(model, data, valid, device, cohort["frames"], cfg["seed"], steps=steps)
            if not np.isfinite(value):
                raise ValueError("Nonfinite holdout score")
            state["validation"].append({"update": index+1, "unobserved_mae": value})
            if state["selected"] is None or value < state["selected"]:
                state["selected"] = value
                save(best, dict(model=model.state_dict(), state=state))
                state["best_sha"] = sha256(best)
            if any(not torch.equal(a, frozen[k]) for k, a in model.codec.state_dict().items()):
                raise AssertionError("Frozen codec changed")
            atomic_json(output / "validation.json", state["validation"])
            save(last, checkpoint(model, optimizer, state))
            emit("TRANSFER_VALIDATION", arm=arm, **state["validation"][-1])
        elif (index+1) % 64 == 0:
            save(last, checkpoint(model, optimizer, state))
        if index < 2 or (index+1) % 16 == 0:
            emit("TRANSFER_UPDATE", arm=arm, update=index+1, total=total,
                 seconds=time.perf_counter()-started, **report)
    if not best.is_file() or state["best_sha"] != sha256(best):
        raise ValueError("No verified validation-selected weights")
    model.load_state_dict(load(best, device)["model"], strict=True)
    return best, state["selected"]
