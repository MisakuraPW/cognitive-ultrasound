"""Image-supervised recursive conditional flow, a causal acquisition head and a dual readout.

This module has no teacher inputs. Only the simulator and the training loss see full images.
"""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .rb_cold import interpolate
from .rb_dual import Dual
from .rb_model import Block, ld

K = 4
N = 112
DEPTH = 56
PHASES = 8
LINES = 14


class Belief(NamedTuple):
    current: torch.Tensor       # [batch, particle, depth, angle]
    future: torch.Tensor        # paired one-frame forecast
    last: torch.Tensor          # last actually measured low frequency value
    age: torch.Tensor           # frames since last measurement
    seen: torch.Tensor          # phases already used in this block

    def take(self, n):
        return type(self)(*(v.repeat_interleave(n, 0) for v in self))


def mask_of(phase):
    return torch.arange(N, device=phase.device)[None] % PHASES == phase[:, None]


def jump(t, batch, device):
    return torch.full((batch,), (3 * t) % PHASES, device=device, dtype=torch.long)


def split_depth(x):
    # Keep all angles throughout. Interleave only adjacent depth samples.
    return torch.cat([x[:, :, ::2], x[:, :, 1::2]], 1)


def join_depth(x):
    return torch.stack(x.chunk(2, 1), 3).flatten(2, 3)


def low(x):
    return .5 * (x[..., ::2, :] + x[..., 1::2, :])


class JointFlow(nn.Module):
    """Sample (current, next) conditioned on a *sparse* prefix, warm or cold."""

    def __init__(self):
        super().__init__()
        self.register_buffer("depth", torch.linspace(-1, 1, DEPTH)[None, :, None])
        self.kernel = nn.Parameter(torch.tensor(
            [.05, .15, .35, .70, 1., .70, .35, .15, .05]).view(1, 1, 1, 9))
        self.encoder = nn.Sequential(
            nn.Conv2d(12 * 2, 32, 3, padding=1), nn.SiLU(),
            Block(32, 1), Block(32, 2), Block(32, 4), Block(32, 1),
            nn.Conv2d(32, 20, 3, padding=1))
        self.velocity = nn.Sequential(
            nn.Conv2d(16 + 4 + 1, 24, 3, padding=1), nn.SiLU(),
            Block(24, 1), Block(24, 2), nn.Conv2d(24, 4, 3, padding=1))

    def context(self, y, mask, old):
        """Return the reference, shared features and actual bounded innovation."""
        measured = mask[:, None, :]
        obs, detail = ld(torch.where(measured, y, 0.)).unbind(1)
        zero = torch.zeros_like(obs)
        if old is None:
            prior = interpolate(obs, mask)
            last, previous, spread = zero, prior, zero
            age = torch.ones_like(obs[:, 0]) * 16
        else:
            prior = old.future.mean(1)
            previous = old.current.mean(1)
            last, age = old.last, old.age
            spread = old.future.std(1, unbiased=False)
        delta = torch.where(measured, obs - prior, 0.)
        update = F.conv2d(delta[:, None], self.kernel, padding=(0, 4))[:, 0]
        base = prior + update
        spatial = torch.stack([
            obs, detail, measured.expand_as(obs), prior, previous, spread, last,
            (age / 16)[:, None].expand_as(obs), delta, base,
            self.depth.expand_as(obs), torch.ones_like(obs) if old is None else zero], 1)
        enc = self.encoder(split_depth(spatial))
        ref = (base[:, None] + join_depth(enc[:, :4])).clamp(-1.3, 1.3)
        ref = torch.stack([torch.where(measured, obs, ref[:, 0]), ref[:, 1]], 1)
        return ref, enc[:, 4:], obs, age, last, prior, base

    def field(self, u, cond, tau, mask):
        # u [B,K,2,H,W]. The random input is not supplied as a separate feature.
        b, k = u.shape[:2]
        x = split_depth(u.flatten(0, 1))
        t = tau.reshape(b * k, 1, 1, 1).expand(-1, 1, *x.shape[-2:])
        v = join_depth(self.velocity(torch.cat([x, cond.repeat_interleave(k, 0), t], 1)))
        v = v.reshape_as(u)
        return torch.stack([v[:, :, 0].masked_fill(mask[:, None, None], 0), v[:, :, 1]], 2)

    def forward(self, y, mask, old, noise, new_block):
        ref, c, obs, age, last, prior, base = self.context(y, mask, old)
        scale = .16 if old is None else .12
        u = torch.stack([noise[:, :, 0].masked_fill(mask[:, None, None], 0),
                         noise[:, :, 1]], 2) * scale
        steps = 4 if old is None else 2
        for i in range(steps):
            tau = u.new_full(u.shape[:2], i / steps)
            u = u + self.field(u, c, tau, mask) / steps
        draw = (ref[:, None] + u).clamp(-1.5, 1.5)
        z = torch.where(mask[:, None, None], obs[:, None], draw[:, :, 0])
        taken = mask[:, :PHASES]
        seen = taken if old is None or new_block else old.seen | taken
        state = Belief(z, draw[:, :, 1], torch.where(mask[:, None], obs, last),
                       torch.where(mask, 0., (age + 1).clamp_max(16)), seen)
        return state, (ref, c, prior, base)

    def losses(self, state, ctx, mask, target, valid_next, eps, tau):
        """Conditional flow matching plus finite-step calibration, no teacher forcing.

        target is used only by this training path. If the next observation is
        unavailable the complete joint CFM term is omitted, not zero-imputed.
        """
        ref, cond, _, base = ctx
        b = len(ref)
        residual = target - ref.detach()
        a = torch.stack([eps[:, 0].masked_fill(mask[:, None], 0.), eps[:, 1]], 1)
        p = torch.lerp(a, residual, tau.view(b, 1, 1, 1))
        v = self.field(p[:, None], cond, tau[:, None], mask)[:, 0]
        fm = (v - (residual - a)).square().mean((1, 2, 3)) * valid_next
        anchors = (ref - target).square().mean((2, 3))
        mean = anchors[:, 0] + valid_next * anchors[:, 1]
        # Fair marginal CRPS. For K independent noise draws this estimates
        # E|Z-X| - E|Z-Z'|/2, without rewarding a collapsed ensemble.
        def score(z, x):
            s = z.sort(dim=1).values
            weights = z.new_tensor([-3., -1., 1., 3.])[None, :, None, None]
            dispersion = (s * weights).sum(1) / (K * (K - 1))
            return ((z - x[:, None]).abs().mean(1) - dispersion).mean((1, 2))
        crps = score(state.current, target[:, 0]) + valid_next * score(state.future, target[:, 1])
        local = ((base - target[:, 0]).square() * (~mask)[:, None]).mean((1, 2))
        return torch.stack([fm, mean, crps, local], 1)


def features(belief):
    """Pre-measurement features for all eight competing 14-line sets."""
    x, f = belief.current, belief.future
    mean = f.mean(1)
    a, b = x - x.mean(1, keepdim=True), f - mean[:, None]
    std = b.square().mean(1).sqrt()
    # Paired motion and angular correlation. Invariant to joint particle permutations.
    temporal = (a * b).mean(1)
    angular = (b * F.pad(b[..., :-1], (1, 0))).mean(1)
    x = torch.stack([mean, x.mean(1), f.mean(1) - x.mean(1), std,
                     (f - x).std(1, unbiased=False), temporal, angular, belief.last,
                     (mean - belief.last).abs()], 1)
    # Seven depth bands per angle. Includes a position coordinate, no next-frame data.
    x = x.reshape(len(f), 9, 7, 8, N).mean(3).flatten(1, 2)
    angle = torch.linspace(-1, 1, N, device=f.device)[None].expand(len(f), -1)
    return torch.cat([x, (belief.age / 16)[:, None], angle[:, None]], 1)


class PhaseValue(nn.Module):
    """Rank complete actions. No independently sorted columns or local suppression."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(65, 48, 1), nn.SiLU(),
                                  nn.Conv1d(48, 48, 5, padding=2), nn.SiLU(),
                                  nn.Conv1d(48, 24, 5, padding=2), nn.SiLU())
        self.value = nn.Sequential(nn.Conv1d(48, 24, 1), nn.SiLU(), nn.Conv1d(24, 1, 1))

    def forward(self, x):
        z = self.body(x).reshape(len(x), 24, LINES, PHASES)
        y = torch.cat([z.mean(2), z.amax(2)], 1)
        return self.value(y)[:, 0]

    def plan(self, state, t):
        score = self(features(state))
        if t % PHASES:
            score = score.masked_fill(state.seen, -torch.inf)
        return score.argmax(1)


class NativeSystem(nn.Module):
    def __init__(self):
        super().__init__()
        self.belief = JointFlow()
        self.reader = Dual("predict")

    def receive(self, y, mask, old, memory, noise, t, delayed=True):
        b, ctx = self.belief(y, mask, old, noise, not t % PHASES)
        # The reader has its own memory. It cannot feed the acquisition path.
        s, late, pred, _ = self.reader(y, mask, b.current.detach(), memory, delayed and t >= 2)
        return b, s, late, pred, ctx


def rng_noise(x, rng):
    return torch.randn(len(x), K, 2, DEPTH, N, device=x.device, generator=rng)


def reveal(full, mask):
    return torch.where(mask[:, None], full, 0.)


def all_actions(model, state, memory, current, previous, noise, t):
    """Training/diagnostics only. All branches start from one unchanged history."""
    phases = torch.arange(PHASES, device=current.device).repeat(len(current))
    m = mask_of(phases)
    def rep(x):
        return x.repeat_interleave(PHASES, 0)
    x = rep(current)
    branch = type(memory)(*(rep(v) for v in memory))
    _, s, late, pred, _ = model.receive(reveal(x, m), m, state.take(PHASES), branch, rep(noise), t)
    def mse(z):
        return z.square().mean((1, 2))
    now = mse(pred - x) - mse(s.image - x)
    extra = torch.zeros_like(now)
    if t >= 2:
        truth = rep(previous)
        extra = mse(branch.image - truth) - mse(late - truth)
    return now.view(-1, PHASES), extra.view(-1, PHASES)
