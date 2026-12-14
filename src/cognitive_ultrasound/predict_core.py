"""Sparse causal simulation and conditional probabilistic flow on the 56 x 112 chart."""

import time
import torch
from torch import nn
from .student_flow import to_tokens, to_chart, depth_chart
from .student_train import generator
from .sequence_belief import choose
from .fast_belief.model import Residual

HORIZONS = (1, 2, 4, 8)


def tick(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def normal(x, rng):
    return torch.randn(x.shape, device=x.device, generator=rng)


def packed(model, z):
    return to_tokens(z, model.layout)


def chart(model, s):
    return to_chart(s, model.layout)


def process_noise(model, state, rng):
    return packed(
        model,
        torch.randn(
            len(state), state.shape[1], 56, 112, device=state.device, generator=rng
        ),
    )


def cold(model, pair, m, y, k, rng):
    if k == 4:
        return model.initialize(
            pair,
            m,
            y,
            torch.randn(len(pair), 2, 56, 112, device=y.device, generator=rng),
        )
    if k not in (2, 8, 16, 32):
        raise ValueError("unsupported ensemble")
    p = depth_chart(torch.where(m[:, None, None], y[:, None], pair))
    if k == 2:
        return packed(model, p)
    eps = torch.randn(len(pair), 2, k // 4, 56, 112, device=y.device, generator=rng)
    z = p[:, :, None] + 0.025 * torch.cat((eps, -eps), 2)
    return packed(model, z.flatten(1, 2))


def reveal(x, m):
    return torch.where(m[:, None], x, 0.0)


def integrate(model, h, y, m, eps, nfe=2, scheme="euler", component="all"):
    if nfe < 1 or scheme not in ("euler", "heun") or (scheme == "heun" and nfe % 2):
        raise ValueError("invalid solver call budget")
    ctx = model.context(y, m, h)
    x = h + 0.08 * eps
    steps = nfe if scheme == "euler" else nfe // 2

    def velocity(z, t):
        v = model.field(z, z.new_full((len(z),), t), ctx)
        if component == "center":
            return v.mean(1, keepdim=True)
        if component == "relative":
            return v - v.mean(1, keepdim=True)
        return v

    for j in range(steps):
        v = velocity(x, j / steps)
        if scheme == "heun":
            v = 0.5 * (v + velocity(x + v / steps, (j + 1) / steps))
        x = x + v / steps
    return x


def crps_parts(z, target):
    # Sorted identity for the pairwise term avoids quadratic ensemble workspace.
    k = z.shape[1]
    order = torch.arange(k, device=z.device, dtype=z.dtype)
    width = (z.sort(1).values * (2 * order + 1 - k)[None, :, None, None]).sum(1) / (
        k * k
    )
    ae = (z - target[:, None]).abs().mean(1)
    return ae - width, ae - width * k / (k - 1)


class FutureFlow(nn.Module):
    """Particle-permutation equivariant conditional velocity. Never writes to the filter."""

    def __init__(self, width=32):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(8, width, 3, padding=1),
            Residual(width, width),
            Residual(width, width),
            nn.Conv2d(width, 1, 3, padding=1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def context(self, z, prev, m, horizon):
        mu = z.mean(1)
        return torch.stack(
            (
                mu,
                z.std(1, unbiased=False),
                mu - prev,
                m[:, None].expand_as(mu).float(),
                horizon[:, None, None].expand_as(mu) / 8.0,
            ),
            1,
        )

    def field(self, x, z, ctx, t):
        b, k, d, w = x.shape
        features = torch.cat(
            (
                x[:, :, None],
                z[:, :, None],
                ctx[:, None].expand(-1, k, -1, -1, -1),
                t[:, None, None, None, None].expand(b, k, 1, d, w),
            ),
            2,
        )
        return self.body(features.flatten(0, 1)).reshape_as(x)

    def forward(self, z, prev, m, horizon, eps):
        ctx = self.context(z, prev, m, horizon)
        x = z + 0.04 * eps
        for t in (0.0, 0.5):
            x = x + 0.5 * self.field(x, z, ctx, x.new_full((len(x),), t))
        return x

    def loss(self, z, prev, m, horizon, eps, target, t):
        source = z + 0.04 * eps
        xt = torch.lerp(source, target[:, None], t[:, None, None, None])
        v = self.field(xt, z, self.context(z, prev, m, horizon), t)
        flow = (v - (target[:, None] - source)).square().mean()
        pred = self(z, prev, m, horizon, eps)
        return flow + 0.25 * crps_parts(pred, target)[0].mean()


@torch.no_grad()
def trajectory(
    model,
    frames,
    initial,
    name,
    *,
    policy=None,
    forced=None,
    seed="online",
    k=4,
    nfe=2,
    scheme="euler",
    component="all",
    timed=False
):
    """At t, read only mask[t], assimilate once and commit mask[t+1]. Include final state."""
    pair, mask, obs = initial
    device = frames.device
    rng = generator(device, name, seed)
    prng = generator(device, name, "forecast")
    if not torch.equal(reveal(frames[:1], mask), obs):
        raise ValueError("Invalid cold observation")
    if forced is not None and not torch.equal(forced[:1], mask):
        raise ValueError("Cold mask changed")
    state = cold(model, pair, mask, obs, k, rng)
    z = chart(model, state)
    prev = z.mean(1)
    states, masks, latency = [], [], []
    for i in range(len(frames)):
        if i:
            obs = reveal(frames[i : i + 1], mask)
            if timed:
                start = tick(device)
            state = integrate(
                model,
                state,
                obs,
                mask,
                process_noise(model, state, rng),
                nfe,
                scheme,
                component,
            )
            z = chart(model, state)
        masks.append(mask)
        states.append(z)
        if i == len(frames) - 1:
            break
        if forced is not None:
            mask = forced[i + 1 : i + 2]
        elif policy is None:
            mask = model.action(state)
        else:
            prior = policy(z, prev, mask, z.new_ones(1), normal(z, prng))
            mask = model.action(packed(model, prior))
        if timed and i:
            mask.cpu()
            latency.append(tick(device) - start)
        prev = z.mean(1)
    z, m = torch.cat(states), torch.cat(masks)
    if not torch.isfinite(z).all() or not (m.sum(1) == 14).all():
        raise FloatingPointError("Invalid trajectory")
    return z, m, latency


def weighted(x, eligible):
    return (x * eligible).sum() / eligible.expand_as(x).sum().clamp_min(1)


def rank(x):
    return x.argsort(-1).argsort(-1).float()


def rank_corr(x, y):
    a, b = rank(x), rank(y)
    return nn.functional.cosine_similarity(
        a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True), dim=-1
    ).mean()


def quality(z, target, eligible):
    e = eligible[:, None]
    mu = z.mean(1)
    sd = z.std(1, unbiased=False)
    err = (mu - target).abs()
    lo, hi = z.amin(1), z.amax(1)
    emp, fair = crps_parts(z, target)
    v = (z.diff(dim=-1).abs().mean(1) - target.diff(dim=-1).abs()).square()
    covered = ((target >= lo) & (target <= hi)).float()
    bins = sd.mul(10).floor().clamp(0, 4)
    calibration = sum(
        ((err.square() - sd.square()) * e * (bins == i)).sum().abs() for i in range(5)
    ) / e.expand_as(mu).sum().clamp_min(1)
    return dict(
        mae=weighted(err, e),
        crps=weighted(emp, e),
        fair_crps=weighted(fair, e),
        coverage=weighted(covered, e),
        width=weighted(hi - lo, e),
        sd=weighted(sd, e),
        calibration=calibration,
        variogram=weighted(v, e[..., 1:] & e[..., :-1]),
        bias=weighted(mu - target, e),
    )


def plain(row):
    keys = list(row)
    values = torch.stack([row[k] for k in keys]).detach().cpu()
    if not torch.isfinite(values).all():
        raise FloatingPointError("Non-finite scores")
    return dict(zip(keys, values.tolist()))


def diagnostic(z, m, target):
    q = quality(z[1:], target[1:], ~m[1:])
    err = (z.mean(1) - target).abs()
    for label, idx in zip(
        ("early", "middle", "late"),
        torch.arange(1, len(m), device=m.device).tensor_split(3),
    ):
        q[label] = weighted(err[idx], ~m[idx, None])
    q["lag2"] = (m[2:] & m[:-2]).sum(-1).float().mean()
    q["angles8"] = m.unfold(0, min(len(m), 8), 1).any(-1).sum(-1).float().mean()
    q["temporal"] = (z.mean(1).diff(dim=0) - target.diff(dim=0)).abs().mean()
    q["spread_rank"] = rank_corr(z.std(1, unbiased=False).mean(1), err.mean(1))
    return plain(q)


def greedy_prefix(scores, n=13):
    a = scores.clone()
    cols = torch.arange(112, device=a.device)
    context = torch.zeros_like(a, dtype=torch.bool)
    penalty = torch.ones_like(a)
    for _ in range(n):
        best = a.masked_fill(context, -torch.inf).argmax(-1, keepdim=True)
        context.scatter_(1, best, True)
        d = (cols - best).square()
        factor = torch.where(d <= 4, -torch.expm1(-0.5 * d.float()), 1.0)
        a = a * factor
        penalty = penalty * factor
    return context, penalty
