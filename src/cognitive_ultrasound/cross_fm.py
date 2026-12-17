"""Paired chart conjugation, teacher-free after the shared cold frame."""

import sys, time
from pathlib import Path
import torch
import numpy as np
from .cross_lock import setup, jobs, read, artifact, fetch, commit_array, PRIMARY, ARMS
from .predict_core import (
    packed,
    chart,
    cold,
    generator,
    process_noise,
    integrate,
    reveal,
    depth_chart,
    crps_parts,
    tick,
)
from .predict_run import configure, load, StudentFlow, environment
from .evolve_gpu import action, change
from .preparation.common import atomic_json

WIDTH = {"PP": 1, "PI": 1, "global": 112, "block4": 4, "block16": 16}


def permutation(device, n, t, width):
    key = generator(device, n, "coupled-permutation", t)
    u = torch.rand((1, 4, 1, 112), device=device, generator=key)
    return u[..., ::width].argsort(1).repeat_interleave(width, -1)


def perm(z, p):
    return z.gather(1, p.expand_as(z))


def paired_step(model, z, y, m, eps, p):
    a = perm(z, p)
    b = perm(eps, p)
    u = integrate(model, packed(model, a), y, m, packed(model, b))
    return perm(chart(model, u), p.argsort(1))


@torch.no_grad()
def roll(model, x, init, n, arm, forced=None):
    pair, m, y = init
    key = generator(x.device, n, "online" if arm != "seed" else "alternate")
    legacy = generator(x.device, n, "column")
    z = chart(model, cold(model, pair, m, y, 4, key))
    zs = []
    masks = [m]
    proposals = []
    checks = []
    shift = []
    for t in range(1, len(x)):
        if arm == "legacy":
            z = change(z, "shuffle", legacy)
        prop = action(model, z, arm)
        m = prop if forced is None else forced[t : t + 1]
        y = reveal(x[t : t + 1], m)
        eps = chart(model, process_noise(model, packed(model, z), key))
        if arm in WIDTH:
            p = permutation(x.device, n, t, WIDTH[arm])
            a = perm(z, p)
            checks.append(
                torch.stack(
                    [
                        (a.sort(1).values - z.sort(1).values).abs().amax(),
                        (
                            model.scores(packed(model, a))
                            - model.scores(packed(model, z))
                        )
                        .abs()
                        .amax(),
                    ]
                )
            )
            shift.append((action(model, a, arm) != prop).sum())
            z = paired_step(model, z, y, m, eps, p)
        else:
            z = chart(
                model, integrate(model, packed(model, z), y, m, packed(model, eps))
            )
        zs.append(z)
        proposals.append(prop)
        masks.append(m)
    states = torch.cat(zs)
    masks = torch.cat(masks)
    check = torch.stack(checks).amax(0).tolist() if checks else [0.0, 0.0]
    if (
        check[0] != 0
        or check[1] > 2e-4
        or not (masks.sum(1) == 14).all()
        or not torch.isfinite(states).all()
    ):
        raise ValueError((arm, check))
    return (
        states,
        masks,
        torch.cat(proposals),
        check + [int(torch.stack(shift).sum()) if shift else 0],
    )


def measure(z, target, free):
    mae = (z.mean(1) - target).abs()
    crps = crps_parts(z, target)[0]
    sd = z.std(1, unbiased=False)
    return torch.stack(
        [(v.mean(1) * free).sum(-1) / free.sum(-1) for v in (mae, crps, sd)], 1
    )


@torch.no_grad()
def simulate(model, x, init, n):
    results = {}
    timings = []
    for label in (
        "II",
        "global",
        "PP",
        "PI",
        "IP",
        "block4",
        "block16",
        "legacy",
        "seed",
        "physical",
        "top",
    ):
        parent = {"PI": "II", "IP": "PP", "global": "II"}.get(label)
        start = tick(x.device)
        results[label] = roll(
            model, x, init, n, label, results[parent][1] if parent else None
        )
        timings.append((label, tick(x.device) - start))
        if label == "global":
            d = (results["II"][0] - results[label][0]).abs().amax().item()
            if d > 2e-4:
                raise ValueError(("global permutation", d))
    for k, j in [("PI", "II"), ("IP", "PP")]:
        if not torch.equal(results[k][1], results[j][1]):
            raise ValueError("mask crossing")
    common = ~(results["II"][1][1:] | results["PP"][1][1:])
    target = depth_chart(x[1:])
    out = {"global_error": np.array(d)}
    for label in ARMS:
        z, m, p, check = results[label]
        free = common if label in PRIMARY else ~(m[1:] | results["II"][1][1:])
        vals = measure(z, target, free)
        ref = measure(results["II"][0], target, free)
        out[label] = m.cpu().numpy()
        out[label + "_proposal"] = p.cpu().numpy()
        out[label + "_metrics"] = torch.cat((vals, vals - ref), 1).cpu().numpy()
        out[label + "_control"] = np.asarray(check)
        out[label + "_seconds"] = np.array(dict(timings)[label])
    return out


def main(out, data, phase):
    base, info = setup(out, data)
    dev = configure(False, 3)
    model = StudentFlow("a-large", stable=True)
    model.load_state_dict(load(base / "selected.pt")["model"], strict=True)
    model.to(dev).eval().requires_grad_(False)
    atomic_json(out / ("torch_" + phase + ".json"), environment(dev))
    for i, n in jobs(info, phase):
        path = artifact(out, "fm", n)
        x, a, identity = read(out, data, n, info)
        if fetch(path, identity) is not None:
            continue
        start = time.monotonic()
        init = [
            torch.as_tensor(v[None], device=dev)
            for v in (
                a["resume_posterior_samples"][..., -1],
                a["mask"],
                a["measurement"][..., 0],
            )
        ]
        vals = simulate(model, torch.as_tensor(x[..., 0], device=dev), init, n)
        commit_array(
            path, vals, source=identity, case=n, seconds=time.monotonic() - start
        )
        print(
            "CROSS_FM",
            i + 1,
            n,
            len(x),
            float(vals["global_error"]),
            time.monotonic() - start,
            flush=True,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
