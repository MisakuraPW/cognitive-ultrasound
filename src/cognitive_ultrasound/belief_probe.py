"""Paired diagnostics. The target trace is never passed to an autonomous transition."""

import sys
from pathlib import Path
import numpy as np
import torch
from .belief_lock import locked, bind, TEACHER, WEIGHT, VAL, PILOT, CAP
from .fast_belief.runner import configure, load
from .student_train import generator, normal, initial
from .student_protocol import (
    read_case,
    commit_array,
    archive_arrays,
    committed,
    frames_for,
    report_bundle,
)
from .student_flow import CHART, StudentFlow, to_tokens, to_chart, depth_chart, choose
from .sequence_belief import crps
from .preparation.common import atomic_json, read_json
from .provenance import sha256


def corr(a, b):
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return torch.nn.functional.cosine_similarity(a, b, dim=-1, eps=1e-10)


def scores(z, pred, act, goal, raw, other):
    mu = z.mean(1)
    sd = z.std(1, unbiased=False)
    return dict(
        mean_mae=(mu - goal.mean(1)).abs().mean(),
        spread_mae=(sd - goal.std(1, unbiased=False)).abs().mean(),
        score_corr=corr(pred, raw).mean(),
        overlap=(act & other).sum(-1).float().mean(),
        increment_mae=(mu.diff(dim=0) - goal.mean(1).diff(dim=0)).abs().mean(),
    )


def integration(model, h, y, m, e):
    ctx = model.context(y, m, h)
    start = h + 0.08 * e
    paths = {}
    for steps in (1, 2, 4, 16):
        x = start
        vs = []
        for j in range(steps):
            v = model.field(x, x.new_full((len(x),), j / steps), ctx)
            vs.append(v.flatten(1))
            x = x + v / steps
        paths[steps] = x
    v = torch.stack(vs)
    length = v.norm(dim=-1).mean(0)
    chord = (x - start).flatten(1).norm(dim=-1)
    res = {
        "arc_ratio": (length / chord.clamp_min(1e-9)).mean(),
        "direction_cosine": torch.nn.functional.cosine_similarity(v[0], v[-1]).mean(),
    }
    for k in (1, 2, 4):
        res[f"nfe{k}_rms"] = (paths[k] - x).square().mean().sqrt()
        res[f"nfe{k}_overlap"] = (
            (model.action(paths[k]) & model.action(x)).sum(-1).float().mean()
        )
    return res


def tensor_metrics(xs):
    return {k: torch.stack([x[k] for x in xs]).mean() for k in xs[0]}


def physical(z, target, mask):
    missing = (~mask)[:, None]
    mu = z.mean(1)
    error = (mu - target).abs()
    miss = error.mul(missing).mean((1, 2)) * 112 / 98
    return dict(
        unobserved_mae=miss.mean(),
        late_mae=miss[-16:].mean(),
        temporal_mae=(mu.diff(dim=0) - target.diff(dim=0)).abs().mean(),
        observed_mae=(error * mask[:, None]).mean() * 8,
        crps=(crps(z, target) * missing).mean() * 112 / 98,
        dispersion=z.std(1, unbiased=False).mean(),
    )


@torch.no_grad()
def inspect(model, a, frames, name, device, pilot=False, flow=True):
    truth = torch.as_tensor(frames[..., 0], device=device)
    masks = torch.as_tensor(a["mask"], device=device)
    n = len(truth)
    y = truth.masked_fill(~masks[:, None], 0)
    if not torch.equal(
        y.transpose(1, 2)[masks],
        torch.as_tensor(a["measurements"].reshape(-1, 112), device=device),
    ):
        raise ValueError("Not the same measured columns")
    pair = torch.as_tensor(a["posterior"], device=device)
    target = depth_chart(pair)
    raw = torch.as_tensor(a["raw_scores"], device=device)
    action = torch.as_tensor(a["next_action"], device=device)
    result = {}
    fine = []
    trace = {}
    for mode in ("rec", "auto", "force", "resample"):
        rng = generator(device, name, "online" if mode != "resample" else "fixed-alt")
        state = initial(model, a, device, rng)
        states = [state]
        observed = [y[:1]]
        used = [masks[:1]]
        for t in range(1, n):
            if mode == "auto":
                mask = model.action(state)
                obs = truth[t : t + 1].masked_fill(~mask[:, None], 0)
            else:
                mask = masks[t : t + 1]
                obs = y[t : t + 1]
            eps = to_tokens(normal((1, 4, *CHART), device, rng), model.layout)
            if mode == "force" and t > 1:
                # Independent bridge perturbation; preserve the shared integration noise stream.
                bridge = generator(device, name, "force", t)
                state = model.initialize(
                    pair[t - 1 : t],
                    masks[t - 1 : t],
                    y[t - 1 : t],
                    normal((1, 2, *CHART), device, bridge),
                )
            if mode == "rec" and flow and t in (1, 4, 8, 16, 32, 48, 63):
                fine.append(integration(model, state, obs, mask, eps))
            state = model.advance(state, obs, mask, eps, 2)
            states.append(state)
            observed.append(obs)
            used.append(mask)
        z = to_chart(torch.cat(states), model.layout)
        pred = model.scores(torch.cat(states))
        act = choose(pred)
        mask = torch.cat(used)
        if mode == "auto" and not torch.equal(act[:-1], mask[1:]):
            # Batched scoring may round differently from the online one-item call.
            act = torch.cat([mask[1:], model.action(states[-1])])
        if mode == "auto" and pilot:
            trace = {
                k: v.cpu().numpy()
                for k, v in dict(
                    chart=z[:CAP],
                    scores=pred[:CAP],
                    actions=act[:CAP],
                    mask=mask[:CAP],
                    observed=torch.cat(observed)[:CAP],
                ).items()
            }
        if mode == "rec":
            prior = (z, pred, act)
        if mode == "resample":
            row = scores(z, pred, act, *prior)
        else:
            row = physical(z[1:], depth_chart(truth[1:]), mask[1:])
            if mode != "auto":
                row.update(
                    scores(z[1:], pred[1:], act[1:], target[1:], raw[1:], action[1:])
                )
        result.update({mode + "_" + k: v for k, v in row.items()})
    if fine:
        result.update(tensor_metrics(fine))
    return numeric(result), trace


def numeric(row):
    if not all(torch.isfinite(x).item() for x in row.values()):
        raise FloatingPointError("Nonfinite diagnostic")
    return {k: float(v) for k, v in row.items()}


def run(model, out, data, device, kind):
    root, _, c, _ = locked(out, data)
    names = c["groups"]["train"][-128:]
    for i, name in enumerate(names):
        path = out / "diagnosis" / (name + ".json")
        if path.exists():
            continue
        a = read_case(root, c, data, "train", name)
        frames = frames_for(data, "train", name)
        row, trace = inspect(
            model, a, frames, name, device, kind == "f0" and i < PILOT, kind != "m7"
        )
        if trace:
            commit_array(out / "probe" / (name + ".npz"), trace, case=name)
        atomic_json(path, dict(case=name, frames=len(frames), **row))
        if i % 8 == 0:
            print("BELIEF_PROBE", kind, i + 1, len(names))
    return [read_json(out / "diagnosis" / (n + ".json")) for n in names]


def paired(out, a, name):
    path = out / "probe" / (name + ".npz")
    ref = out / "paired" / (name + ".npz")
    if (
        not committed(path)
        or not committed(ref)
        or read_json(ref.with_suffix(".json"))["probe"] != sha256(path)
    ):
        raise ValueError("Incomplete paired traces")
    student, other = archive_arrays(path), archive_arrays(ref)
    n = len(student["mask"])
    values = {}
    for tag, src, keys in [
        ("own", student, ("chart", "scores", "actions")),
        ("seed", a, ("posterior", "raw_scores", "next_action")),
    ]:
        z, r, m = [torch.as_tensor(src[k][1:n]) for k in keys]
        if tag == "seed":
            z = depth_chart(z)
        p, q, b = [
            torch.as_tensor(other[tag + "_" + k][1:n])
            for k in ("posterior", "scores", "actions")
        ]
        values.update(
            {tag + "_" + k: v for k, v in scores(z, r, m, depth_chart(p), q, b).items()}
        )
    return dict(case=name, frames=n, **numeric(values))


def means(rows):
    return {
        k: float(np.mean([r[k] for r in rows]))
        for k in rows[0]
        if k not in ("case", "frames")
    }


def main(stage, out, data):
    root, base, c, v = locked(out, data)
    bind(
        out,
        dict(
            kind="f0",
            weight=WEIGHT,
            teacher=TEACHER,
            validation=VAL,
            revision=(out / "revision.txt").read_text().strip(),
        ),
    )
    if stage == "measure":
        device = configure(False, 3)
        model = StudentFlow("a-large", stable=True).to(device)
        model.load_state_dict(load(base / "selected.pt", device)["model"])
        run(model.eval(), out, data, device, "f0")
        return
    names = c["groups"]["train"][-128:]
    rows = [read_json(out / "diagnosis" / (n + ".json")) for n in names]
    probes = [
        paired(out, read_case(root, c, data, "train", n), n) for n in names[:PILOT]
    ]
    import csv

    for fname, values in (("mechanisms", rows), ("paired", probes)):
        with (out / (fname + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(values[0]))
            w.writeheader()
            w.writerows(values)
    atomic_json(
        out / "summary.json",
        dict(
            training_tail=means(rows),
            same_observations=means(probes),
            cases=len(rows),
            paired=len(probes),
        ),
    )
    report_bundle(
        out, ["model_run.json", "summary.json", "mechanisms.csv", "paired.csv"]
    )
    atomic_json(out / "complete.json", read_json(out / "analysis_receipt.json"))
    print("M4_M5_M6_OK")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
