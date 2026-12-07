"""Official causal snapshots, matched one-frame branches and frozen downstream replay."""

import argparse
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from .delayed_casl import CONFIG
from .flow_attribution import (
    MODES,
    case_path,
    fold,
    lock_inputs,
    targets,
    timing_root,
    validation_choice,
)
from .hybrid_casl import Official, quality, replay
from .hybrid_contract import case_file, official_seed, rotation, sample, truth
from .preparation.casl import Adapter
from .preparation.common import atomic_json, atomic_npz, emit, read_json
from .provenance import sha256
from .speedbench import CoarseProfile, measurements


def checked_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def from_history(a, j):
    return {k[5:]: v[j] for k, v in a.items() if k.startswith("snap_")}


def sync_action(engine, measured):
    started = time.perf_counter()
    data = engine.jax.numpy.asarray(measured)
    _, state = engine.adapter.agent.recover(data, engine.adapter.state)
    action = np.asarray(state.selected_lines, dtype=bool)
    elapsed = time.perf_counter() - started
    engine.adapter.state = state
    if action.sum() != 14:
        raise ValueError("Official selector produced the wrong budget")
    return action, elapsed


def cold_prefix(engine, frames, cold):
    engine.adapter.restore(cold)
    masks, measured = [cold["mask"]], [cold["measurement"]]
    posterior = [cold["resume_posterior_samples"]]
    next_mask = cold["next_mask"]
    seconds = [float(cold["seconds"])]
    for frame in frames[1:3]:
        mask = next_mask
        y = sample(frame, mask)
        # Keep the real measurement FIFO and seed sequence. Drop only warm initialization.
        engine.adapter.state = replace(engine.adapter.state, posterior_samples=None)
        _, next_mask, _, elapsed = engine.step(y, mask, collect_action=True)
        masks.append(mask)
        measured.append(y)
        posterior.append(np.asarray(engine.adapter.state.posterior_samples))
        seconds.append(elapsed)
    if len(masks) != 3 or not np.isfinite(posterior).all():
        raise ValueError("Invalid common three-cold-frame prefix")
    return dict(
        prefix_masks=np.stack(masks),
        prefix_y=np.stack(measured),
        prefix_posterior=np.stack(posterior),
        prefix_seconds=np.asarray(seconds),
    )


def official_history(engine, frames, cold, pick):
    engine.adapter.restore(cold)
    masks, observed, snaps, actions = [cold["mask"]], [cold["measurement"]], [], []
    action, warm = cold["next_mask"], []
    for i, image in enumerate(frames[1:], 1):
        masks.append(action)
        observed.append(sample(image, action))
        action, elapsed = sync_action(engine, observed[-1])
        warm.append(elapsed)
        if i in pick:
            snaps.append(engine.adapter.arrays())
            actions.append(action)
    return dict(
        mask=np.stack(masks),
        measurement=np.stack(observed),
        indices=np.asarray(pick),
        native_next=np.stack(actions),
        native50_action_s=np.asarray(warm),
        **{f"snap_{key}": np.stack([s[key] for s in snaps]) for key in snaps[0]},
    )


def save_prepare(output, group, name, work):
    file = case_path(output, "common", group, name)
    marker = file.with_suffix(".json")
    if marker.exists():
        receipt = read_json(marker)
        if receipt["sha256"] != sha256(file):
            raise ValueError("Committed common trajectory was modified")
        return
    value = work()
    atomic_npz(file, **value)
    atomic_json(marker, dict(sha256=sha256(file), frames=len(value["mask"])))


def load_cold(prior, group, name, frames, seed):
    file = case_file(prior / "cold", fold(group), name)
    cold = checked_npz(file)
    if int(cold["seed"]) != official_seed(seed, name) or not np.array_equal(
        cold["measurement"], sample(frames[0], cold["mask"])
    ):
        raise ValueError("Archived cold posterior belongs to different data or seed")
    return cold


def timing(official, coarse, frames, cold):
    result = {}
    # Repeat after compilation using an identical input trajectory for both runtimes.
    for name, model in (("official50", official), ("coarse4", coarse)):
        model.adapter.restore(cold)
        _, first_warm = sync_action(model, sample(frames[1], cold["next_mask"]))
        first = []
        for repeat in range(2):
            model.adapter.restore(cold)
            for t, frame in enumerate(frames[1:], 1):
                # Force the same actual observations without timing the forced-mask rewrite.
                mask = rotation(cold["mask"], t)
                model.adapter.force_lines(np.flatnonzero(mask))
                model.jax.block_until_ready(model.adapter.state.mask)
                _, elapsed = sync_action(model, sample(frame, mask))
                if t >= 5 and t < len(frames) - 1:
                    first.append(elapsed)
        stats = model.jax.devices()[0].memory_stats() or {}
        result[name] = dict(
            warm_action_s=first,
            first_warm_including_jit_s=first_warm,
            peak_shared_allocator_bytes=stats.get("peak_bytes_in_use"),
        )
    return result


def prepare(data, jobs, output, checkpoint, lock, prior):
    init = time.perf_counter()
    official = Official(checkpoint)
    from ulsa.entropy import pixelwise_entropy

    entropy = official.jax.jit(lambda images: pixelwise_entropy(images, 1.0).sum(-2))
    init = time.perf_counter() - init
    plan = lock["protocol"]
    for group, names in plan["groups"].items():
        for i, name in enumerate(names):
            frames = truth(data, fold(group), name, plan["caps"][group])
            if len(frames) < 7:
                raise ValueError(f"Locked video is too short for attribution: {name}")
            cold = load_cold(prior, group, name, frames, lock["official_seed"])

            def work():
                record = official_history(
                    official, frames, cold, targets(len(frames), plan["targets"])
                )
                particles = record["snap_resume_posterior_samples"][..., -1]
                record["official_entropy"] = np.asarray(
                    entropy(official.jax.numpy.asarray(particles))
                )
                record.update(cold_prefix(official, frames, cold))
                return record

            save_prepare(output, group, name, work)
            if i in (0, len(names) - 1) or (i + 1) % 10 == 0:
                emit("ATTRIBUTION_COMMON", group=group, cases=i + 1, total=len(names))
    timefiles = timing_root(output)
    if any(
        not case_path(timefiles, "official_time", "develop", n, ".json").is_file()
        for n in plan["groups"]["develop"][:4]
    ):
        tick = time.perf_counter()
        coarse = Official.__new__(Official)
        coarse.adapter = Adapter(
            dict(CONFIG, checkpoint=str(checkpoint)),
            CoarseProfile("jax_coarse4", steps=4, dps=4).variant(),
        )
        coarse.jax = coarse.adapter.jax
        coarse_init = time.perf_counter() - tick
        for name in plan["groups"]["develop"][:4]:
            frames = truth(data, "development", name)
            cold = load_cold(prior, "develop", name, frames, lock["official_seed"])
            file = case_path(timefiles, "official_time", "develop", name, ".json")
            if not file.is_file():
                current = official.cold(frames[0], int(cold["seed"]))
                if not np.array_equal(current["mask"], cold["mask"]):
                    raise ValueError("Current cold-start mask changed")
                record = timing(official, coarse, frames, cold)
                record.update(
                    init_s={"official50": init, "coarse4": coarse_init},
                    cold_s=float(current["seconds"]),
                    historical_cold_s=float(cold["seconds"]),
                )
                atomic_json(file, record)


def mean_rows(rows):
    return {
        m: float(np.mean([v[m] for v in rows]))
        for m in ("psnr", "ssim", "mae", "unobserved_mae")
    }


def branch_case(engine, frames, history, scores):
    if not np.array_equal(scores["indices"], history["indices"]):
        raise ValueError("Different causal branch targets")
    actions = scores["actions"]
    if actions.shape != (len(history["indices"]), len(MODES), 112) or not np.all(
        actions.sum(-1) == 14
    ):
        raise ValueError(
            "Counterfactual action tensor does not contain 14 lines per arm"
        )
    observations, common_deltas, timings = (
        {m: [] for m in MODES},
        {m: [] for m in MODES[1:]},
        [],
    )
    for j, t in enumerate(history["indices"]):
        target = frames[t + 1]
        source = from_history(history, j)
        baseline = None
        for k, mode in enumerate(MODES):
            engine.adapter.restore(source)
            mask = actions[j, k]
            predicted, _, _, seconds = engine.step(
                sample(target, mask), mask, force=True
            )
            if not k:
                baseline, base_mask = predicted, mask
            else:
                common = ~(mask | base_mask)
                common_deltas[mode].append(
                    float(
                        np.abs(predicted - target)[:, common].mean()
                        - np.abs(baseline - target)[:, common].mean()
                    )
                )
            score = measurements(
                target, predicted, np.broadcast_to(mask[None, :, None], target.shape)
            )
            observations[mode].append(dict(frame=int(t + 1), **score))
            timings.append(seconds)
    return dict(
        quality={m: mean_rows(v) for m, v in observations.items()},
        rows=observations,
        common_unobserved_delta={
            m: float(np.mean(x)) for m, x in common_deltas.items()
        },
        reconstruction_s=sum(timings),
    )


def branches(data, output, checkpoint, lock):
    model = Official(checkpoint)
    for group in ("develop", "confirm"):
        names = lock["protocol"]["groups"][group]
        for i, name in enumerate(names):
            file = case_path(output, "branches", group, name, ".json")
            if file.exists():
                continue
            frames = truth(data, fold(group), name)
            history = checked_npz(case_path(output, "common", group, name))
            scores = checked_npz(case_path(output, "scores", group, name))
            record = branch_case(model, frames, history, scores)
            atomic_json(file, dict(case=name, **record))
            if i in (0, len(names) - 1) or (i + 1) % 5 == 0:
                emit("ATTRIBUTION_BRANCHES", group=group, cases=i + 1, total=len(names))
        if group == "develop":
            validation_choice(output, names)


def closed(data, output, checkpoint, lock, prior):
    model = Official(checkpoint)
    names = lock["protocol"]["groups"]["confirm"]
    for i, name in enumerate(names):
        file = case_path(output, "closed_density", "confirm", name, ".json")
        if file.exists():
            continue
        frames = truth(data, "development", name)
        cold = load_cold(prior, "confirm", name, frames, lock["official_seed"])
        trained = checked_npz(case_path(output, "closed_actions", "confirm", name))
        q, later, timing, preview = {}, {}, {}, {}
        for mode in (
            "one_frame",
            "selected",
            "third_only",
            "three_history",
            "native_second",
        ):
            masks = trained["mask_" + mode]
            measured = np.stack(
                [sample(frame, mask) for frame, mask in zip(frames, masks, strict=True)]
            )
            recovered, _, wall = replay(model, cold, masks, measured)
            rows, scores = quality(frames, recovered, masks)
            q[mode] = scores["all"]
            later[mode] = mean_rows(rows[3:])
            timing[mode] = float(wall)
            if i < 2:
                preview[mode] = recovered[[0, 3, len(recovered) // 2, -1]]
        if i < 2:
            atomic_npz(file.with_suffix(".npz"), **preview)
        atomic_json(
            file,
            dict(
                case=name,
                quality=q,
                from_fourth=later,
                replay_s=timing,
                startup_s=trained["startup_s"].tolist(),
            ),
        )
        if i in (0, len(names) - 1) or (i + 1) % 5 == 0:
            emit("ATTRIBUTION_CLOSED", cases=i + 1, total=len(names))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "branches", "closed"))
    for key in ("data", "jobs", "output", "checkpoint"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    lock, prior = lock_inputs(a.output, a.data, a.jobs, a.checkpoint)
    if a.stage == "prepare":
        prepare(a.data, a.jobs, a.output, a.checkpoint, lock, prior)
    elif a.stage == "branches":
        branches(a.data, a.output, a.checkpoint, lock)
    else:
        closed(a.data, a.output, a.checkpoint, lock, prior)
