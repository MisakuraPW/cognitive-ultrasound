"""Frozen F0/F2. No warm diffusion inside these interventions."""

import sys
from pathlib import Path
import numpy as np
import torch
from .predict_run import (
    locked,
    bind,
    configure,
    environment,
    split,
    frozen,
    WEIGHTS,
    source,
    tensors,
    TEACHER,
    VAL,
)
from .predict_core import (
    packed,
    chart,
    integrate,
    cold,
    generator,
    process_noise,
    reveal,
    choose,
    depth_chart,
    quality,
    plain,
    tick,
    trajectory,
)
from .student_protocol import committed, commit_array
from .preparation.common import read_json, atomic_json, digest
from .provenance import sha256
from .evolve_metrics import matches, coverage, points

CHANGES = ("depth", "angle", "center", "spread", "shuffle", "global")
RULES = ("top", "physical", "joint")
OLD = "flow-student-belief-predict-1958934"


def change(z, mode, rng=None):
    if mode == "global":
        return z.flip(1)
    if mode == "shuffle":
        # One independent permutation per angle, shared across depth.
        p = torch.rand(
            (*z.shape[:2], 1, z.size(-1)), device=z.device, generator=rng
        ).argsort(1)
        return z.gather(1, p.expand_as(z))
    if mode in ("depth", "angle"):
        dim = -2 if mode == "depth" else -1
        return z.unflatten(dim, (-1, 4)).mean(dim).repeat_interleave(4, dim)
    if mode in ("center", "spread"):
        mu = z.mean(1, keepdim=True)
        if mode == "center":
            return z - mu + change(change(mu, "depth"), "angle")
        return mu + 0.25 * (z - mu)
    raise ValueError(mode)


def joint(z):
    # Each candidate is a depth vector. D-optimal rank<=3 surrogate
    # using one scalar linear observation of the depth mean per column.
    a = z.mean(2)
    a = a - a.mean(1, keepdim=True)
    a = a / a.square().mean((1, 2), keepdim=True).clamp_min(1e-8).sqrt() / 2
    mask = torch.zeros_like(a[:, 0], dtype=torch.bool)
    q = torch.eye(4, device=z.device).expand(len(a), 4, 4)
    for _ in range(14):
        qa = q @ a
        pick = (a * qa).sum(1).masked_fill(mask, -torch.inf).argmax(1, keepdim=True)
        mask.scatter_(1, pick, True)
        index = pick[:, None].expand(-1, 4, 1)
        b = qa.gather(2, index)
        q = q - b @ b.transpose(1, 2) / (
            1 + (b * a.gather(2, index)).sum(1, keepdim=True)
        ).clamp_min(1)
    return mask


def action(model, z, mode):
    if mode == "joint":
        return joint(z)
    if mode == "physical":
        return choose(z.var(1, unbiased=False).mean(1))
    scores = model.scores(packed(model, z))
    if mode == "top":
        return torch.zeros_like(scores, dtype=torch.bool).scatter_(
            1, scores.topk(14).indices, True
        )
    return choose(scores)


def roll(model, x, init, n, mode, write=False, forced=None):
    rng = generator(x.device, n, "online")
    shuffle = generator(x.device, n, "column")
    pair, m, y = init
    h = cold(model, pair, m, y, 4, rng)
    states = []
    masks = []
    proposals = []
    for t in range(len(x)):
        if t:
            noise = process_noise(model, h, rng)
            if write and mode == "global":
                # Carry the same permutation through both state and update noise.
                noise = noise.flip(1)
            h = integrate(model, h, reveal(x[t : t + 1], m), m, noise)
            if write and mode == "global":
                h = h.flip(1)
        z = chart(model, h)
        r = change(z, mode, shuffle) if mode in CHANGES else z
        if write:
            h = packed(model, r)
        states.append(r if write else z)
        masks.append(m)
        if t < len(x) - 1:
            proposal = action(model, r, mode)
            proposals.append(proposal)
            m = proposal if forced is None else forced[t + 1 : t + 2]
    return torch.cat(states), torch.cat(masks), torch.cat(proposals)


def metrics(z, m, ref, bm, truth):
    common = ~(m | bm)
    actual = quality(z, truth, common)
    base = quality(ref, truth, common)
    err = ((z.mean(1) - truth).abs().mean(1) * common).sum(1) / common.sum(1)
    return plain(
        dict(
            mae=actual["mae"],
            crps=actual["crps"],
            sd=actual["sd"],
            d_mae=actual["mae"] - base["mae"],
            d_crps=actual["crps"] - base["crps"],
            mae_p95=err.quantile(0.95),
            late=err[-16:].mean(),
            shift=(z.mean(1) - ref.mean(1)).abs().mean(),
        )
    )


def compare(model, z, base, a, b, reference):
    def scores(u, model):
        return torch.cat([model.scores(packed(model, x)) for x in u.split(32)])

    s = scores(z[:-1], model)
    ref = scores(base[:-1], reference)
    diff = (s - ref).abs()
    return {
        **matches(a.cpu().numpy(), b.cpu().numpy()),
        **plain(
            dict(
                score_delta=diff.mean(),
                score_max=diff.max(),
                score_relative=diff.mean() / ref.abs().mean().clamp_min(1e-8),
            )
        ),
    }


def saved(out, n, device, tag):
    path = out.parent / OLD / "trace" / (n + ".npz")
    origin = out.parent / OLD
    rec = read_json(origin / "evaluation" / (n + ".json"))
    run = digest(
        [read_json(origin / "model_run.json"), read_json(origin / "selected.json")]
    )
    if not committed(path) or rec["sha"] != sha256(path) or rec["run"] != run:
        raise ValueError(n)
    with np.load(path) as d:
        m = torch.as_tensor(d[tag], device=device)
    if m.dtype != torch.bool or m.shape[1] != 112 or not (m.sum(1) == 14).all():
        raise ValueError(n)
    return m


@torch.no_grad()
def analyze(models, x, init, n, refmask, f2mask, donor):
    f = models["f0"]
    ref, m, _ = trajectory(f, x, init, n, forced=refmask)
    if len(m) != len(refmask):
        raise ValueError(n)
    ref_action = m[1:]
    truth = depth_chart(x)
    rows = []
    paths = {"f0": m, "donor": donor}

    def add(label, z, mask, prop, view=None, model=f):
        if not torch.isfinite(z).all() or not (mask.sum(1) == 14).all():
            raise ValueError(label)
        v = z if view is None else view
        vals = metrics(z[1:], mask[1:], ref[1:], m[1:], truth[1:])
        vals.update(compare(model, v, ref, prop, ref_action, f))
        vals.update(
            {
                "proposal_" + key: value
                for key, value in coverage(prop.cpu().numpy()).items()
            }
        )
        rows.append(dict(group=label, **vals, **coverage(mask[1:].cpu().numpy())))

    add("archived/f0", ref, m, ref_action)
    # Replay checks also cover the final state, with no phantom action.
    for label, model, kw in [
        ("f0-replay", f, {}),
        ("seed", f, dict(seed="perturb")),
        ("f2", models["f2"], {}),
    ]:
        z, _, _ = trajectory(model, x, init, n, forced=m, **kw)
        prop = torch.cat([model.action(packed(model, b)) for b in z[:-1].split(32)])
        add("forced/" + label, z, m, prop, model=model)
        paths[label] = torch.cat((m[:1], prop))
    # Refresh only the random input of the decision frame on identical history.
    alt = m.clone()
    for t in points(len(x)):
        h = packed(f, ref[t - 2 : t - 1])
        am = m[t - 1 : t]
        eps = process_noise(f, h, generator(x.device, n, "decision", t))
        alt[t : t + 1] = f.action(integrate(f, h, reveal(x[t - 1 : t], am), am, eps))
    paths["refresh"] = alt
    for mode in CHANGES:
        view = change(ref, mode, generator(x.device, n, "view"))
        proposal = torch.cat([action(f, b, mode) for b in view[:-1].split(32)])
        add("read/" + mode, view, m, proposal)
        paths["read_" + mode] = torch.cat((m[:1], proposal))
        z, mask, p = roll(f, x, init, n, mode, True, m)
        add("write_fixed/" + mode, z, mask, p)
        z, mask, p = roll(f, x, init, n, mode, True)
        add("write_auto/" + mode, z, mask, p)
        z, mask, p = roll(f, x, init, n, mode)
        add("read_auto/" + mode, z, mask, p)
    for mode in RULES:
        prop = torch.cat([action(f, b, mode) for b in ref[:-1].split(32)])
        paths[mode] = torch.cat((m[:1], prop))
        add("read/" + mode, ref, m, prop)
        z, mask, p = roll(f, x, init, n, mode)
        add("auto/" + mode, z, mask, p)
    angle = torch.arange(112, device=x.device)
    for name, mask, model in [
        ("f2", f2mask, models["f2"]),
        ("donor", donor, f),
        ("static", (angle % 8 == 0).expand_as(m).clone(), f),
        (
            "rotate",
            angle[None] % 8 == torch.arange(len(m), device=x.device)[:, None] % 8,
            f,
        ),
    ]:
        mask[:1] = m[:1]
        z, _, _ = trajectory(model, x, init, n, forced=mask)
        add("auto/" + name, z, mask, mask[1:], model=model)
    return rows, {k: v.cpu().numpy() for k, v in paths.items()}


def run(out, data, phase):
    root, base, c, v = locked(out, data)
    _, dev, names = split(c, v)
    device = configure(False, 3)
    models = frozen(base, device)
    old = read_json(out.parent / OLD / "model_run.json")
    if old["evaluation"] != names or old["val"] != VAL or old["weights"] != WEIGHTS:
        raise ValueError("P7 identity")
    lock = dict(
        teacher=TEACHER,
        val=VAL,
        models=WEIGHTS,
        dev=dev,
        names=names,
        paired=names[:32],
        gpu=environment(device)["gpu"],
        precision="FP32",
        revision=(out / "revision.txt").read_text().strip(),
        source=OLD,
    )
    bind(out, lock)
    print("EVOLVE_LOCK", lock["gpu"], flush=True)
    for i, n in enumerate(names):
        if (i < 2) != (str(phase) == "pilot"):
            continue
        path = out / "traces" / (n + ".npz")
        receipt = out / "cases" / (n + ".json")
        if receipt.exists():
            if not committed(path) or read_json(receipt)["sha"] != sha256(path):
                raise ValueError(n)
            continue
        start = tick(device)
        x, init = tensors(source(root, v, data, n, True), device)
        mask = saved(out, n, device, "f0")
        other = names[(i + 1) % len(names)]
        om = saved(out, other, device, "f0")[1:]
        donor = torch.cat(
            (mask[:1], om[torch.arange(len(mask) - 1, device=device) % len(om)])
        )
        rows, paths = analyze(
            models, x, init, n, mask, saved(out, n, device, "f2"), donor
        )
        commit_array(path, paths, case=n, donor=other, lock=digest(lock))
        elapsed = tick(device) - start
        atomic_json(receipt, dict(case=n, sha=sha256(path), rows=rows, wall_s=elapsed))
        print("EVOLVE_B", i + 1, len(names), n, len(x), elapsed, flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
