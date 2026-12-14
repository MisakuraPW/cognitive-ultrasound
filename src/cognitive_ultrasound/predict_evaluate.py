"""Paired branches and scoring. All truth use outside reveal() is retrospective."""

import numpy as np
import torch
from .predict_core import (
    process_noise,
    depth_chart,
    HORIZONS,
    packed,
    chart,
    reveal,
    integrate,
    normal,
    tick,
    quality,
    diagnostic,
    plain,
    weighted,
    rank_corr,
    crps_parts,
    trajectory,
    greedy_prefix,
    generator,
)


def forecasts(model, head, z, m, truth, name):
    prev = torch.cat((z[:1].mean(1), z[:-1].mean(1)))
    current = z.mean(1)
    lag = current - prev
    results = {}
    for h in HORIZONS:
        rows = []
        rng = generator(z.device, name, "forecast")
        for i in range(0, len(z) - h, 32):
            end = min(len(z) - h, i + 32)
            ids = slice(i, end)
            y = truth[i + h : end + h]
            base = z[ids]
            pred = head(
                base,
                prev[ids],
                m[ids],
                base.new_full((len(base),), float(h)),
                normal(base, rng),
            )
            # Same target for every risk ranking, including persistence and extrapolation.
            risk = (y - current[ids]).abs().mean(1)
            for key, a in [
                ("persist", base),
                ("linear", base + lag[ids, None] * h),
                ("flow", pred),
            ]:
                q = quality(a, y, torch.ones_like(m[ids]))
                raw = model.scores(packed(model, a))
                q["risk_rank"] = rank_corr(raw, risk)
                q["top14_risk"] = risk.gather(1, raw.topk(14).indices).mean()
                rows.append((key, len(base), q))
            rows.append(
                (
                    "motion",
                    len(base),
                    dict(risk_rank=rank_corr(lag[ids].abs().mean(1), risk)),
                )
            )
        for key in ("persist", "linear", "flow", "motion"):
            items = [(n, q) for label, n, q in rows if label == key]
            results[f"h{h}_{key}"] = plain(
                {k: sum(n * q[k] for n, q in items) / (len(z) - h) for k in items[0][1]}
            )
    return results


def exchange(model, head, z, m, t, name):
    prev = z[t - 2 : t - 1].mean(1)
    x = z[t - 1 : t]
    s = model.scores(packed(model, x))
    prng = generator(z.device, name, "swap-pred", t)
    f = model.scores(
        packed(model, head(x, prev, m[t - 1 : t], x.new_ones(1), normal(x, prng)))
    )
    context, penalty = greedy_prefix(s)
    # Exclude an independent rotating quarter of the grid from ALL candidate actions.
    held = (torch.arange(112, device=z.device) % 4 == t % 4) & ~context[0]
    ids = torch.where(~(context[0] | held))[0]
    masks = context.expand(len(ids), -1).clone()
    masks[torch.arange(len(ids), device=z.device), ids] = True
    picks = {
        key: (score * penalty)[0, ids].argmax()
        for key, score in (("current", s), ("forecast", f))
    }
    return masks, held, ids, picks


def branches(model, prior, masks, frame, eps):
    values = []
    for block in masks.split(12):
        h = packed(model, prior).expand(len(block), -1, -1, -1)
        y = reveal(frame, block)
        values.append(chart(model, integrate(model, h, y, block, eps.expand_as(h))))
    return torch.cat(values)


def intervention(models, head, states, m, frames, truth, name):
    result = []
    count = np.zeros((112, 112), np.int64)
    totals = {
        key: np.zeros_like(count, dtype=float)
        for key in ("mae_gain", "crps_gain", "sd_drop", "change")
    }
    matrices = {}
    # Four evenly spaced blocks, rotating target columns in each.
    times = sorted(
        {
            int(i) + j
            for i in np.linspace(2, len(m) - 4, 4)
            for j in range(4)
            if 2 <= int(i) + j < len(m)
        }
    )
    for arm in ("f0", "f2"):
        count.fill(0)
        for a in totals.values():
            a.fill(0)
        for t in times:
            masks, held, ids, picks = exchange(
                models["f0"], head, states["f0"], m, t, name
            )
            prior = states[arm][t - 1 : t]
            eps = normal(
                packed(models[arm], prior), generator(m.device, name, "branch", t)
            )
            z = branches(models[arm], prior, masks, frames[t : t + 1], eps)
            target = truth[t : t + 1]
            mu = z.mean(1)
            vals = dict(
                mae_gain=(mu - target).abs().mean(1),
                crps_gain=crps_parts(z, target)[0].mean(1),
                sd_drop=z.std(1, unbiased=False).mean(1),
                change=(mu - prior.mean(1)).abs().mean(1),
            )
            # Relative to mean of legal swaps. Scores on held angles only.
            columns = torch.where(held)[0]
            ix = np.ix_(ids.cpu().numpy(), columns.cpu().numpy())
            count[ix] += 1
            losses = vals["crps_gain"][:, held].mean(1)
            oracle = losses.argmin()
            repeat = m[t - 1, ids]
            for k, v in vals.items():
                v = v[:, held]
                difference = v.mean(0) - v
                totals[k][ix] += (difference if k != "change" else v).cpu().numpy()
            result.append(
                dict(
                    case=name,
                    arm=arm,
                    t=t,
                    targets=int(held.sum()),
                    options=len(ids),
                    current_col=int(ids[picks["current"]]),
                    forecast_col=int(ids[picks["forecast"]]),
                    reference=float(losses.mean()),
                    oracle=float(losses[oracle]),
                    current=float(losses[picks["current"]]),
                    forecast=float(losses[picks["forecast"]]),
                    repeat_delta=(
                        float(losses[repeat].mean() - losses[~repeat].mean())
                        if repeat.any() and (~repeat).any()
                        else None
                    ),
                )
            )
        matrices[arm + "_count"] = count.copy()
        matrices.update({arm + "_" + k: v.copy() for k, v in totals.items()})
    return result, matrices


def numerics(model, frames, initial, name, z, m, target):
    # Fixed actions and replay noise isolate numerical differences.
    short = min(64, len(frames))
    f, mask, ref, y = frames[:short], m[:short], z[:short], target[:short]
    values = {}
    fine = trajectory(model, f, initial, name, forced=mask, nfe=16)[0]
    plans = [("k" + str(k), dict(k=k)) for k in (2, 8, 16, 32)]
    plans += [
        ("euler1", dict(nfe=1)),
        ("euler4", dict(nfe=4)),
        ("heun2", dict(scheme="heun")),
        ("heun4", dict(scheme="heun", nfe=4)),
        ("center", dict(component="center")),
        ("relative", dict(component="relative")),
        ("alt_seed", dict(seed="alt")),
    ]
    a = model.action(packed(model, ref))
    for label, args in [("euler2_k4", None), ("euler16", None)] + plans:
        start = tick(f.device)
        w = (
            (ref if label == "euler2_k4" else fine)
            if args is None
            else trajectory(model, f, initial, name, forced=mask, **args)[0]
        )
        seconds = tick(f.device) - start
        row = diagnostic(w, mask, y)
        row.update(
            score_agreement=float(
                rank_corr(
                    model.scores(packed(model, w)), model.scores(packed(model, ref))
                )
            ),
            center_rms4=float((w.mean(1) - ref.mean(1)).square().mean().sqrt()),
            center_rms16=float((w.mean(1) - fine.mean(1)).square().mean().sqrt()),
            overlap4=float((a & model.action(packed(model, w))).sum(-1).float().mean()),
        )
        if args is not None:
            row["fixed_replay_s"] = seconds
        values[label] = row
    return values


def local_velocity(model, z, m, frames, name):
    # Evaluate both Euler substeps at the actual states along F0, without changing the trajectory.
    h = packed(model, z[:-1])
    rng = generator(z.device, name, "online")
    torch.randn(1, 2, 56, 112, device=z.device, generator=rng)
    eps = torch.cat([process_noise(model, x, rng) for x in h.split(1)])
    ctx = model.context(reveal(frames[1:], m[1:]), m[1:], h)
    x = h + 0.08 * eps
    q = {}
    for j in (0, 1):
        v = torch.cat(
            [
                model.field(
                    x[i : i + 16],
                    x.new_full((len(x[i : i + 16]),), j * 0.5),
                    tuple(c[i : i + 16] for c in ctx),
                )
                for i in range(0, len(x), 16)
            ]
        )
        mean = v.mean(1, keepdim=True)
        q[f"center_energy{j}"] = mean.square().mean()
        q[f"relative_energy{j}"] = (v - mean).square().mean()
        x = x + 0.5 * v
    q["batched_state_rms"] = (chart(model, x) - z[1:]).square().mean().sqrt()
    return plain(q)


@torch.no_grad()
def evaluate(models, head, frames, initial, name, pilot):
    device = frames.device
    truth = depth_chart(frames)
    row = {}
    states = {}
    times = {}
    traces = {}
    overall = tick(device)
    for key in ("f0", "f1", "f2", "predict"):
        model = models.get(key, models["f0"])
        begin = tick(device)
        z, m, lat = trajectory(
            model,
            frames,
            initial,
            name,
            policy=head if key == "predict" else None,
            timed=True,
        )
        times[key] = tick(device) - begin
        traces[key] = m.cpu().numpy()
        row[key] = diagnostic(z, m, truth)
        row[key].update(
            action_ms=1000 * np.mean(lat), p95_ms=1000 * np.quantile(lat, 0.95)
        )
        if key == "f0":
            baseline = m
            states[key] = z
            row["velocity"] = local_velocity(model, z, m, frames, name)
        elif key == "predict":
            common = ~(m | baseline)
            for label, value in (("base", states["f0"]), ("future", z)):
                q = quality(value[1:], truth[1:], common[1:])
                q["next_risk"] = weighted(
                    (value[:-1].mean(1) - truth[1:]).abs(), common[1:, None]
                )
                row["common_" + label] = plain(q)
        else:
            t = tick(device)
            aligned = trajectory(model, frames, initial, name, forced=baseline)[0]
            times[key + "_fixed"] = tick(device) - t
            states[key] = aligned
            row[key + "_fixed"] = diagnostic(aligned, baseline, truth)
    times["state_scoring_and_velocity"] = tick(device) - overall - sum(times.values())
    start = tick(device)
    row.update(forecasts(models["f0"], head, states["f0"], baseline, truth, name))
    times["forecasts_scored"] = tick(device) - start
    swaps = []
    mat = {}
    if pilot:
        start = tick(device)
        row.update(
            numerics(models["f0"], frames, initial, name, states["f0"], baseline, truth)
        )
        for tag in ("f1", "f2"):
            net = models[tag]
            w = trajectory(
                net, frames[:64], initial, name, forced=baseline[:64], seed="alt"
            )[0]
            a, b = (packed(net, q) for q in (w, states[tag][:64]))
            row[tag + "_seed"] = dict(
                score_agreement=float(rank_corr(net.scores(a), net.scores(b))),
                center_rms4=float(
                    (w.mean(1) - states[tag][:64].mean(1)).square().mean().sqrt()
                ),
                overlap4=float((net.action(a) & net.action(b)).sum(-1).float().mean()),
            )
        times["numerics"] = tick(device) - start
        start = tick(device)
        swaps, mat = intervention(models, head, states, baseline, frames, truth, name)
        times["intervention"] = tick(device) - start
    return dict(
        case=name, frames=len(frames), metrics=row, times=times, swaps=swaps
    ), dict(**traces, **mat)
