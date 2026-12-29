"""Trajectory particles for retrospectively segmented cine.

One slice at a time. All phases of a returned sweep are available together.
Only the simulator, never the acquisition model, can index the data source.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .cycle import CycleReader, STBlock, mixed_precision
from .physics import adj, as_complex, as_real, encode, fft, ifft, maps, reveal


@dataclass(frozen=True)
class Schedule:
    w: int
    r: int
    lines: int = 0
    reserved: int = 0

    def __post_init__(self):
        if any(type(a) is not int for a in (self.w, self.r, self.lines, self.reserved)):
            raise TypeError("integer budget required")
        if self.w < 16 or self.r < 1 or self.r > self.w or self.lines < 0:
            raise ValueError("invalid schedule")
        if self.k > self.w:
            raise ValueError("fixed increments exceed the grid")
        if not 0 <= self.reserved <= self.q:
            raise ValueError("invalid ACS reservation")

    @property
    def q(self):
        return self.lines or (self.w + 15)//16

    @property
    def beats(self):
        # First whole sweep that buys at least ceil(Ny / R) lines per phase.
        return math.ceil(self.w / (self.r * self.q))

    @property
    def k(self):
        return self.q*self.beats

    @property
    def acs(self):
        return self.reserved or self.q

    def center(self, b, dev):
        j = torch.arange(self.w, device=dev) - self.w//2 + self.acs//2
        return ((j >= 0) & (j < self.acs)).expand(b, -1)

    def info(self):
        return dict(ky=self.w, requested_R=self.r, actual_R=self.w/self.k,
                    lines_per_phase_per_sweep=self.q, lines=self.k, sweeps=self.beats,
                    acs=self.acs, cumulative=[self.q*j for j in range(1, self.beats+1)])


@dataclass(frozen=True)
class Horizon:
    """Known before choosing anything. Remaining includes the pending sweep."""
    w: int
    q: int
    completed: int
    remaining: int

    @classmethod
    def at(cls, schedule, completed):
        if not 0 <= completed < schedule.beats:
            raise ValueError("no remaining sweep")
        return cls(schedule.w, schedule.q, completed, schedule.beats-completed)

    def features(self, like):
        b, h, q, w = self.completed, self.remaining, self.q, self.w
        return like.new_tensor([math.log1p(b), math.log1p(h), math.log1p(q),
                                b*q/w, h*q/w, q/w, b/(b+h), float(h == 1)])


@dataclass(frozen=True)
class Tape:
    obs: torch.Tensor       # [T,C,X,Ky], masked returns only
    mask: torch.Tensor      # [T,Ky]
    last: torch.Tensor      # [T,Ky]
    sens: torch.Tensor      # [1,C,X,Y], fixed basis computed from first ACS
    sweep: int


@dataclass(frozen=True)
class Belief:
    particles: torch.Tensor  # [T,K,X,Y], one column k holds a whole cine hypothesis
    previous: torch.Tensor   # [T,X,Y], entrance ensemble mean
    correction: torch.Tensor # [T,X,Y], returned-line innovation mean

    def context(self):
        p = self.particles
        return torch.cat((as_real(p.mean(1)), as_real(self.previous),
                          as_real(self.correction), p.std(1, correction=0)[:, None]), 1)[:, None]


def receive(data, plan, q, previous=None, *, reserved=0):
    """The sole point at which the simulator reveals a complete new measurement."""
    t, _, _, w = data.shape
    if (t < 2 or plan.shape != (t, w) or plan.dtype != torch.bool
            or (plan.sum(-1) != q).any()):
        raise ValueError("bad whole-sweep action")
    observed = reveal(data, plan)
    if previous is None:
        ctr = Schedule(w, 16, q, reserved).center(1, plan.device)
        if (ctr & ~plan).any():
            raise ValueError("missing reserved calibration lines")
        s = maps(observed.mean(0, keepdim=True), ctr)
        return Tape(observed, plan, plan, s, 1)
    if previous.obs.shape != data.shape or (plan & previous.mask).any():
        raise ValueError("wrong slice shape or repeat measurement")
    return Tape(previous.obs + observed, previous.mask | plan, plan, previous.sens,
                previous.sweep+1)


def gaussian(shape, device, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, device=device, dtype=torch.complex64, generator=gen)


def velocity_features(p):
    # K x 2 x T x X x Y. No merging/pairing of particles from different phases.
    return torch.view_as_real(p).permute(1, 4, 0, 2, 3)


class CineVelocity(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.first = STBlock(16, d)
        self.low = STBlock(d, d)
        self.out = nn.Sequential(STBlock(2*d, d), nn.Conv3d(d, 2, 1))

    def forward(self, u, innovation, cond, tau):
        k = u.size(1)
        clock = torch.ones_like(u.real.transpose(0, 1))[:, None]*tau
        x = torch.cat((velocity_features(u), velocity_features(innovation),
                       cond.expand(k, -1, -1, -1, -1), clock), 1)
        with mixed_precision(u):
            v = self.first(x)
            low = self.low(F.avg_pool3d(v, (1, 2, 2)))
            # Shared spatial features from all phases, plus circular time convolutions.
            low = low + low.mean(2, keepdim=True)
            h = F.interpolate(low, size=v.shape[2:], mode="nearest")
            dv = self.out(torch.cat((v, h), 1)).float()
        return innovation + .10*torch.complex(dv[:, 0], dv[:, 1]).transpose(0, 1)


def innovation_at(p, s, measured_adj, last):
    # Process one complete particle at a time to bound coil workspace.
    return measured_adj - adj(reveal(encode(p, s), last), s)


def recompute(fn, *args):
    if torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
    return fn(*args)


@dataclass(frozen=True)
class FlowInputs:
    source: torch.Tensor
    innovation: torch.Tensor
    condition: torch.Tensor
    steps: int


class Transport(nn.Module):
    def __init__(self, d=20, particles=4, redraw=False):
        super().__init__()
        if particles < 2 or d % 4:
            raise ValueError("particle count or width")
        self.velocity = CineVelocity(d)
        self.k = particles
        self.redraw = redraw

    def prepare(self, tape, prior, seed):
        if (prior is None) != (tape.sweep == 1):
            raise ValueError("only the cold sweep may initialize belief")
        rhs = adj(tape.obs, tape.sens)
        t, h, w = rhs.shape
        expected = (t, self.k, h, w)
        fresh = adj(reveal(tape.obs, tape.last), tape.sens)
        if prior is None:
            source = rhs[:, None] + .08*gaussian(expected, rhs.device, seed)
            mean, spread = rhs, torch.zeros_like(rhs.real)
        else:
            source = prior.particles
            if source.shape != expected:
                raise ValueError("previous ensemble does not match this cine")
            mean, spread = source.mean(1), source.std(1, correction=0)
            if self.redraw:
                # Explicit comparison only. Drop joint hypotheses, retain marginals.
                source = mean[:, None] + spread[:, None]*gaussian(
                    expected, rhs.device, seed + 103*tape.sweep)
        innov = torch.stack([recompute(innovation_at, p, tape.sens, fresh, tape.last)
                             for p in source.unbind(1)], 1)
        psf = ifft(tape.mask.float()).abs()[:, None].expand_as(spread)
        new_psf = ifft(tape.last.float()).abs()[:, None].expand_as(spread)
        cond = torch.cat((as_real(rhs), as_real(mean), as_real(fresh),
                          spread[:, None], psf[:, None], new_psf[:, None],
                          torch.full_like(spread[:, None], float(prior is None)),
                          tape.mask.float().mean(-1)[:, None, None, None].expand(-1, 1, h, w)), 1)
        return FlowInputs(source, innov, cond.permute(1, 0, 2, 3)[None],
                          4 if prior is None else 2)

    def advance(self, inputs):
        u = inputs.source
        for i in range(inputs.steps):
            v = recompute(self.velocity, u, inputs.innovation, inputs.condition,
                          i/inputs.steps)
            u = u + v/inputs.steps
        return Belief(u, inputs.source.mean(1), inputs.innovation.mean(1))

    def matching(self, inputs, target, seed):
        # A separate training-only path. The rollout never integrates this bridge.
        g = torch.Generator(device=target.device).manual_seed(seed)
        tau = torch.rand((), device=target.device, generator=g)
        j = seed % self.k
        a = inputs.source[:, j:j+1].detach()
        delta = target[:, None] - a
        v = recompute(self.velocity, a + tau*delta, inputs.innovation[:, j:j+1].detach(),
                      inputs.condition.detach(), tau)
        return (v-delta).abs().square().mean()


def energy_score(p, target):
    # Finite empirical distribution: pair term has denominator K^2.
    acc = (p-target[:, None]).abs().mean()
    diversity = sum((p[:, i]-p[:, j]).abs().mean()
                    for i in range(p.size(1)) for j in range(i))
    return acc - diversity/(p.size(1)**2)


@torch.no_grad()
def line_features(tape, belief, geometry):
    """Descriptors in the acquired and predicted multi-coil encoding spaces."""
    p = belief.particles
    t, k, h, w = p.shape
    mu = p.mean(1)
    pred = encode(mu, tape.sens)
    def power(x):
        return x.abs().square().sum(1)
    def bands(x):
        return F.adaptive_avg_pool2d(x[:, None], (4, w)).squeeze(1)
    def mag(x):
        return torch.log1p(20*bands(x).clamp_min(0).sqrt())
    spread = sum(power(encode(z-mu, tape.sens)) for z in p.unbind(1))/k
    # Complex phase-to-phase products preserve motion and coil-shared phase.
    cross = (pred * pred.roll(1, 0).conj()).sum(1)
    comp = fft(mu)
    # Preserve the identity of hypothesis k across phases. These features
    # change under a phase-local permutation even if every marginal is fixed.
    diff = fft(p - mu[:, None])
    adjacent = (diff * diff.roll(1, 0).conj()).mean(1)
    global_cross = (diff * diff.mean(0, keepdim=True).conj()).mean(1)
    scale = diff.abs().square().mean(1) + 1e-6
    adjacent = adjacent / (scale*scale.roll(1, 0)).sqrt()
    global_cross = global_cross / (scale*scale.mean(0, keepdim=True)).sqrt()
    radius = (torch.arange(w, device=p.device)-w//2)/(w/2)
    def field(x):
        return x.expand(t, -1, w)
    return torch.cat((mag(power(tape.obs)), mag(power(pred)), mag(spread),
                      mag(power(reveal(pred-tape.obs, tape.mask))),
                      mag(power(pred-pred.roll(1, 0))),
                      torch.asinh(40*bands(cross.real)), torch.asinh(40*bands(cross.imag)),
                      torch.asinh(10*bands(comp.real)), torch.asinh(10*bands(comp.imag)),
                      bands(adjacent.real), bands(adjacent.imag),
                      bands(global_cross.real), bands(global_cross.imag),
                      tape.mask[:, None].float(), tape.last[:, None].float(),
                      field(radius[None, None]), field(radius.abs()[None, None]),
                      field(geometry.reshape(1, 4, 1))), 1).transpose(1, 2)


@dataclass(frozen=True)
class Action:
    delta: torch.Tensor
    scores: torch.Tensor
    logp: torch.Tensor
    predicted: torch.Tensor
    horizon: Horizon | None = None


class BudgetModulation(nn.Module):
    """Change the relative value of actions, never the observation posterior."""
    def __init__(self, d):
        super().__init__()
        self.film = nn.Sequential(nn.Linear(8, d), nn.SiLU(), nn.Linear(d, 2*d))

    def forward(self, features, horizon):
        gain, shift = self.film(horizon.features(features)).chunk(2, -1)
        # A constant added to every logit would cancel under softmax.
        return features*(1+gain.tanh()) + F.silu(features+shift)-F.silu(features)


class Planner(nn.Module):
    """No raw data argument. One plan from one immutable snapshot.

    q differentiable choices in score space; observations remain sealed through
    every slot. A same-phase set embedding and all-phase planned occupancy
    allow later choices to account for the other unexecuted choices.
    """
    def __init__(self, d=64):
        super().__init__()
        self.embed = nn.Sequential(nn.Conv2d(60, d, (1, 5), padding=(0, 2)), nn.SiLU(),
                                   nn.Conv2d(d, d, (1, 5), padding=(0, 2)), nn.SiLU())
        self.near = nn.Conv2d(d, d, (3, 1), padding=(1, 0), padding_mode="circular")
        self.att = nn.Linear(d, d*3)
        self.merge = nn.Sequential(nn.Linear(d*4, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())
        self.error = nn.Linear(d, 1)
        self.unary = nn.Linear(d, 1)
        self.keys = nn.Linear(d, 12)
        self.weights = nn.Linear(d, 4)
        self.modulation = None
        self.start = None

    def enable_horizon(self, flexible_start):
        d = self.keys.in_features
        self.modulation = BudgetModulation(d)
        if flexible_start:
            self.start = nn.Sequential(nn.Linear(9, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())

    def initial_plan(self, schedule, phases, geometry, seed=None, temperature=.55):
        """A simultaneous, premeasurement plan. No patient values, even from ACS."""
        if self.start is None or schedule.acs >= schedule.q:
            raise ValueError("no flexible slots")
        w = schedule.w
        known = schedule.center(phases, geometry.device)
        phase = torch.arange(phases, device=geometry.device)*(2*math.pi/phases)
        ky = (torch.arange(w, device=geometry.device)-w//2)/(w/2)
        z = torch.stack(torch.broadcast_tensors(phase[:, None].sin(), phase[:, None].cos(),
                                                ky, ky.abs(), known.float()), -1)
        proto = geometry.reshape(1, 1, 4).expand(phases, w, -1)
        h = self.start(torch.cat((z, proto), -1)).permute(2, 0, 1)[None]
        action = self.select(h, known, schedule.q-schedule.acs, seed, temperature,
                             Horizon.at(schedule, 0))
        return replace(action, delta=action.delta | known)

    def forward(self, tape, belief, geometry, q, seed=None, temperature=.55, *, schedule=None):
        z = line_features(tape, belief, geometry)
        t, w = tape.mask.shape
        if q < 1 or (tape.mask.sum(1)+q > w).any():
            raise ValueError("no room for a complete plan")
        clock = None
        if self.modulation is not None:
            if (schedule is None or schedule.q != q or schedule.w != w
                    or (tape.mask.sum(1) != tape.sweep*q).any()):
                raise ValueError("missing or mismatched planning budget")
            clock = Horizon.at(schedule, tape.sweep)
        h = self.embed(z.permute(2, 0, 1)[None])
        return self.select(h, tape.mask, q, seed, temperature, clock)

    def select(self, h, known, q, seed, temperature, clock):
        t, w = known.shape
        near = self.near(h)[0].permute(1, 2, 0)
        h = h[0].permute(1, 2, 0)
        query, key, value = self.att(h.mean(1)).chunk(3, -1)
        relation = ((query@key.T)/math.sqrt(query.size(1))).softmax(-1)
        all_phase = (relation@h.flatten(1)).view_as(h)
        shared = (relation@value)[:, None] + h.mean(1, keepdim=True)
        x = self.merge(torch.cat((h, near, all_phase, shared.expand_as(h)), -1))
        # The forecast-error target concerns the measured history alone.
        predicted = self.error(x).squeeze(-1)
        if clock is not None:
            x = self.modulation(x, clock)
        primary = predicted + self.unary(x).squeeze(-1)
        keys = F.normalize(self.keys(x), dim=-1)
        weights = self.weights(x)
        idx = torch.arange(w, device=h.device)
        delta = torch.zeros_like(known)
        logp = torch.zeros(t, device=h.device)
        if seed is not None:
            gen = torch.Generator(device=h.device).manual_seed(seed)
            u = torch.rand(q, t, w, generator=gen, device=h.device).clamp_(1e-6, 1-1e-6)
            gumbel = -(-u.log()).log()
        for i in range(q):
            a = delta.float()
            pool = (a[..., None]*keys).sum(1)/max(1, i)
            sim = (pool[:, None]*keys).sum(-1)
            nearby = F.avg_pool1d(a[:, None], 5, stride=1, padding=2)[:, 0]
            interactions = torch.stack((sim, nearby, relation@a, relation@nearby), dim=-1)
            scores = (primary+(weights*interactions).sum(-1)).masked_fill(known | delta, -torch.inf)
            if i == 0:
                initial = scores
            if seed is None:
                j = scores.argmax(1)
            else:
                scaled = scores/temperature
                j = (scaled+gumbel[i]).argmax(1)
                logp = logp + scaled.log_softmax(1).gather(1, j[:, None])[:, 0]
            delta = delta | (j[:, None] == idx)
        return Action(delta, initial, logp, predicted, clock)


@dataclass(frozen=True)
class Endpoint:
    tape: Tape
    belief: Belief
    action: Action | None


class System(nn.Module):
    def __init__(self, redraw=False, *, width=20, policy=64, reader=24, cascades=6, cg=3,
                 budgeted=False, flexible_start=False):
        super().__init__()
        self.flow = Transport(width, redraw=redraw)
        self.planner = Planner(policy)
        self.reader = CycleReader(reader, cascades, cg)
        self.budgeted = budgeted
        self.flexible_start = flexible_start
        if flexible_start and not budgeted:
            raise ValueError("flexible start requires budget conditioning")
        if budgeted:
            self.planner.enable_horizon(flexible_start)

    def protocol(self, schedule):
        # Keep one common calibration basis per slice for all stopping budgets.
        if self.flexible_start:
            reserved = max(4, (schedule.w+24)//25)
            if reserved >= schedule.q:
                raise ValueError("this grid has no free initial slots")
            return replace(schedule, reserved=reserved)
        if schedule.acs != schedule.q:
            raise ValueError("fixed first sweep requires all its lines")
        return schedule

    def update(self, tape, prior, seed, action=None):
        inputs = self.flow.prepare(tape, prior, seed)
        return Endpoint(tape, self.flow.advance(inputs), action), inputs

    def reconstruct(self, point):
        tape = point.tape
        with mixed_precision(tape.obs):
            return self.reader(tape.obs[:, None], tape.mask[:, None], tape.sens,
                               point.belief.context())

    def cold(self, data, schedule, seed, geometry=None, draw=None, temperature=.55):
        if data.shape[-1] != schedule.w or self.protocol(schedule) != schedule:
            raise ValueError("incorrect first-sweep calibration protocol")
        action = None
        if self.flexible_start:
            action = self.planner.initial_plan(schedule, len(data), geometry, draw, temperature)
            plan = action.delta
        else:
            plan = schedule.center(len(data), data.device)
        tape = receive(data, plan, schedule.q, reserved=schedule.acs)
        return self.update(tape, None, seed, action)

    def step(self, data, old, geometry, q, seed, draw=None, temperature=.55, *, schedule=None):
        action = self.planner(old.tape, old.belief, geometry, q, draw, temperature,
                              schedule=schedule)
        tape = receive(data, action.delta, q, old.tape)
        return self.update(tape, old.belief, seed, action)

    def acquire(self, data, geometry, schedule, seed):
        schedule = self.protocol(schedule)
        point, _ = self.cold(data, schedule, seed, geometry)
        yield point
        for _ in range(1, schedule.beats):
            point, _ = self.step(data, point, geometry, schedule.q, seed, schedule=schedule)
            yield point
