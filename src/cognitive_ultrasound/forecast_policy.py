"""Frozen counterfactual study on the P7 cohort. No reconstruction engines."""

import sys
from pathlib import Path
import numpy as np
import torch
from .predict_core import (
    FutureFlow,
    cold,
    integrate,
    chart,
    packed,
    process_noise,
    normal,
    generator,
    reveal,
    depth_chart,
    tick,
    crps_parts,
    choose,
    quality,
    plain,
    weighted,
    rank_corr,
    greedy_prefix,
    trajectory,
)
from .predict_run import (
    load,
    locked,
    split,
    configure,
    frozen,
    tensors,
    source,
    WEIGHTS,
    bind,
)
from .student_protocol import committed, commit_array
from .preparation.common import atomic_json, read_json, digest
from .provenance import sha256

P7 = "flow-student-belief-predict-1958934"
HEAD = "0fae7ff0b1ad45ee023cd2a0258a94019fd058425950a89e6cdb7aee8ff72a96"
POLICIES = (
    "current",
    "forecast",
    "quota12",
    "quota10",
    "quota7",
    "quota4",
    "mix25",
    "mix50",
    "mix75",
    "recent",
    "age",
    "neighbor",
    "cycle",
)


def assets(out, data):
    device = configure(False, 3)
    teacher, base, c, v = locked(out, data)
    _, dev, names = split(c, v)
    root = out.parent / P7
    old = read_json(root / "model_run.json")
    sel = read_json(root / "selected.json")
    if (
        old["weights"] != WEIGHTS
        or old["development"] != dev
        or old["evaluation"] != names
        or sel["epoch"] != 7
        or sel["sha"] != HEAD
        or sha256(root / "epoch-7.pt") != HEAD
        or read_json(root / "complete.json")["members"]["selected.json"]
        != sha256(root / "selected.json")
    ):
        raise ValueError("P7 identity changed")
    model = frozen(base, device)["f0"]
    head = FutureFlow().to(device).eval()
    head.load_state_dict(load(root / "epoch-7.pt")["model"])
    return teacher, v, root, device, model, head, names, digest([old, sel])


def old_masks(root, name, run, device):
    path = root / "trace" / (name + ".npz")
    rec = read_json(root / "evaluation" / (name + ".json"))
    if not committed(path) or rec["sha"] != sha256(path) or rec["run"] != run:
        raise ValueError(name)
    with np.load(path) as a:
        return [torch.as_tensor(a[k], device=device) for k in ("f0", "predict")]


def near(m):
    return (
        torch.nn.functional.max_pool1d(m.float().unsqueeze(1), 3, 1, 1)
        .squeeze(1)
        .bool()
    )


def strategy(key, s, f, age, last, step):
    if key == "current":
        return choose(s)
    if key == "forecast":
        return choose(f)
    if key == "cycle":
        return ((torch.arange(112, device=s.device) - step) % 8 == 0)[None]
    if key.startswith("mix"):
        w = int(key[3:]) / 100
        return choose(
            (1 - w) * s / s.mean(1, True).clamp_min(1e-9)
            + w * f / f.mean(1, True).clamp_min(1e-9)
        )
    if key == "age":
        return choose(f * (1 + age.clamp(max=32) / 4))
    if key == "recent":
        return choose(f * (0.15 + 0.85 * (age >= 3)))
    if key == "neighbor":
        return choose(f * (1 - 0.85 * near(last)))
    n = int(key[5:])
    prefix, penalty = greedy_prefix(s, n)
    rest = greedy_prefix((f * penalty).masked_fill(prefix, -1.0), 14 - n)[0]
    return prefix | rest


def roll(model, head, x, initial, name, key, check=None):
    rng = generator(x.device, name, "online")
    prng = generator(x.device, name, "forecast")
    p, m, y = initial
    h = cold(model, p, m, y, 4, rng)
    age = torch.zeros_like(m, dtype=torch.float32)
    prev = chart(model, h).mean(1)
    masks = []
    zs = []
    lat = []
    for i in range(len(x)):
        if i:
            obs = reveal(x[i : i + 1], m)
            start = tick(x.device)
            h = integrate(model, h, obs, m, process_noise(model, h, rng))
        z = chart(model, h)
        zs.append(z)
        masks.append(m)
        if i + 1 == len(x):
            break
        age = (age + 1).masked_fill(m, 0.0)
        s = (
            model.scores(h)
            if key not in ("forecast", "age", "recent", "neighbor", "cycle")
            else None
        )
        f = None
        if key not in ("current", "cycle"):
            future = head(z, prev, m, z.new_ones(1), normal(z, prng))
            f = model.scores(packed(model, future))
        prev = z.mean(1)
        m = (
            strategy(key, s, f, age, m, i + 1)
            if key != "cycle"
            else strategy(key, m, None, age, m, i + 1)
        )
        if i:
            m.cpu()
            lat.append(1000 * (tick(x.device) - start))
    a, b = torch.cat(zs), torch.cat(masks)
    if not (b.sum(1) == 14).all() or not torch.isfinite(a).all():
        raise ValueError("Invalid policy")
    if check is not None and not torch.equal(check, b):
        raise ValueError("P7 replay mismatch " + name + " " + key)
    return a, b, dict(ms=float(np.mean(lat)), p95_ms=float(np.quantile(lat, 0.95)))


def metrics(z, m, y, base):
    mask = m[1:]
    both = ~(mask | base[1:])
    a = z[1:]
    q = quality(a, y[1:], both)
    q["own_crps"] = quality(a, y[1:], ~mask)["crps"]
    err = a.mean(1) - y[1:]
    q["temporal"] = weighted(err.diff(dim=0).abs(), (both[1:] & both[:-1])[:, None])
    q["overlap1"] = (mask[1:] & mask[:-1]).float().sum(1).mean() / 14
    q["overlap2"] = (mask[2:] & mask[:-2]).float().sum(1).mean() / 14
    for k in (4, 8, 16, 32):
        if k > len(mask):
            continue
        block = mask.unfold(0, k, 1).any(2)
        q[f"direct{k}"] = block.float().sum(1).mean()
        q[f"blind{k}"] = (~near(block)).float().sum(1).mean()
    t = torch.arange(1, len(mask) + 1, device=m.device)[:, None]
    q["max_gap"] = (t - (t * mask).cummax(0).values).max().float()
    for tag, sl in (("early", slice(None, 16)), ("late", slice(-16, None))):
        q[tag] = weighted(err[sl].abs(), both[sl, None])
        q[tag + "_blind"] = (~near(mask[sl].any(0, keepdim=True))).sum().float()
    return plain(q)


def design(model, z, t, rng):
    # Randomize held angles independently at every probe. Never acquire them during follow-up.
    ctx, _ = greedy_prefix(model.scores(packed(model, z)))
    free = torch.where(~ctx[0])[0]
    free = free[torch.randperm(len(free), device=z.device, generator=rng)]
    held = free[:24]
    ids = free[24:40]
    actions = ctx.expand(len(ids), -1).clone()
    actions[torch.arange(len(ids), device=z.device), ids] = True
    return actions, held, ids


def step(model, z, mask, x, noise):
    h = packed(model, z).expand(len(mask), -1, -1, -1)
    return chart(model, integrate(model, h, reveal(x, mask), mask, noise.expand_as(h)))


def simulate(model, z, f, arms, held, eps):
    # Predictive samples supply synthetic observations, never the actual target.
    losses = []
    for sample in f[0]:
        a = step(model, z, arms, sample.repeat_interleave(2, 0)[None], eps)
        losses.append(crps_parts(a, sample[None])[0][..., held].mean((1, 2)))
    return -torch.stack(losses).mean(0)


def swap(model, head, x, states, m, name, t):
    rng = generator(x.device, name, "design", t)
    arms, held, ids = design(model, states[4][t - 1 : t], t, rng)
    age = (t - 1) - (m[:t] * torch.arange(1, t + 1, device=x.device)[:, None]).amax(
        0
    ).sub(1)
    truth = depth_chart(x)
    rows = []
    for k, history in states.items():
        z = history[t - 1 : t]
        r = generator(x.device, name, "counter", t, k)
        f = head(
            z, history[t - 2 : t - 1].mean(1), m[t - 1 : t], z.new_ones(1), normal(z, r)
        )
        noises = [normal(packed(model, z), r) for _ in range(5)]
        scores = dict(
            center=z.mean(1).abs().mean(1)[0, ids],
            current=model.scores(packed(model, z))[0, ids],
            forecast=model.scores(packed(model, f))[0, ids],
            change=(z.mean(1) - f.mean(1)).abs().mean(1)[0, ids],
            age=age[ids].float(),
            expected=simulate(model, z, f, arms, held, noises[0]),
        )
        first = step(model, z, arms, x[t : t + 1], noises[0])
        for mode in ("fixed", "feedback"):
            a = first
            for lag in range(5):
                if lag:
                    next_mask = choose(
                        model.scores(packed(model, a)).index_fill(1, held, -1.0)
                    )
                    if mode == "fixed":
                        # Fixed schedule must be independent of any future hidden measurements.
                        cols = torch.arange(112, device=x.device)
                        order = (cols - (t + lag)) % 8 * 112 + cols
                        fixed = order.index_fill(0, held, 10000).argsort()[:14]
                        next_mask = torch.zeros_like(arms).index_fill(1, fixed, True)
                    a = step(model, a, next_mask, x[t + lag : t + lag + 1], noises[lag])
                if lag not in (0, 1, 4) or (lag == 0 and mode == "feedback"):
                    continue
                y = truth[t + lag : t + lag + 1]
                loss = crps_parts(a, y)[0][..., held]
                err = (a.mean(1) - y).abs()[..., held]
                spread = a.std(1, unbiased=False)[..., held]
                cost = loss.mean((1, 2))
                gain = cost.mean() - cost
                distance = (ids[:, None] - held[None]).abs()
                actions = model.action(packed(model, a))
                row = dict(
                    case=name,
                    k=k,
                    t=t,
                    lag=lag,
                    mode=mode if lag else "instant",
                    reference=float(cost.mean()),
                    oracle=float(cost.min()),
                    response=float((actions ^ actions[:1]).float().sum(1).mean() / 2),
                )
                for key, s in scores.items():
                    row[key + "_gain"] = float(gain[s.argmax()])
                    row[key + "_rank"] = float(rank_corr(s[None], gain[None]))
                for key, v in (("crps", loss), ("mae", err), ("spread", spread)):
                    diff = (v.mean(0) - v).mean(1)
                    row[key + "_forecast"] = float(
                        diff[scores["forecast"].argmax()].mean()
                    )
                    for group, sel in (("near", distance <= 4), ("far", distance > 4)):
                        row[key + "_" + group] = (
                            float(diff[sel].mean()) if sel.any() else None
                        )
                row["expected_minus_current"] = (
                    row["expected_gain"] - row["current_gain"]
                )
                row["forecast_minus_current"] = (
                    row["forecast_gain"] - row["current_gain"]
                )
                rows.append(row)
    return rows


@torch.no_grad()
def main(out, data):
    teacher, v, root, device, model, head, names, run = assets(out, data)
    lock = dict(
        p7=run,
        revision=(out / "revision.txt").read_text().strip(),
        cases=names,
        swaps=names[:16],
        policies=list(POLICIES),
        gpu=torch.cuda.get_device_name(),
    )
    bind(out, lock)
    for i, n in enumerate(names):
        file = out / "cases" / (n + ".json")
        path = out / "masks" / (n + ".npz")
        if file.exists():
            record = read_json(file)
            if (
                record["lock"] != digest(lock)
                or not committed(path)
                or sha256(path) != record["sha"]
            ):
                raise ValueError("Receipt mismatch")
            continue
        start = tick(device)
        x, init = tensors(source(teacher, v, data, n, True), device)
        y = depth_chart(x)
        masks = old_masks(root, n, run, device)
        results = {}
        traces = {}
        swaps = []
        for j, key in enumerate(POLICIES):
            z, m, times = roll(
                model, head, x, init, n, key, masks[j] if j < 2 else None
            )
            if j == 0:
                base = z
            q = metrics(z, m, y, masks[0])
            ref = metrics(base, m, y, masks[0])
            results[key] = dict(
                **q,
                **times,
                **{
                    "delta_" + metric: q[metric] - ref[metric]
                    for metric in ("mae", "crps", "temporal", "sd", "early", "late")
                },
            )
            traces[key] = m.cpu().numpy()
        if i < 16:
            states = {
                4: base,
                8: trajectory(model, x, init, n, forced=masks[0], k=8)[0],
            }
            for t in np.linspace(3, len(x) - 5, 4, dtype=int):
                swaps.extend(swap(model, head, x, states, masks[0], n, int(t)))
        commit_array(path, traces, case=n)
        row = dict(
            case=n,
            frames=len(x),
            lock=digest(lock),
            sha=sha256(path),
            metrics=results,
            swaps=swaps,
            seconds=tick(device) - start,
        )
        atomic_json(file, row)
        print("POLICY_CASE", i + 1, len(names), n, row["seconds"], flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
