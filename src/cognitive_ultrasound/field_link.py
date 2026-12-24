"""Frozen transition, matched readouts and nested action information sets."""
from copy import deepcopy
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from .field_model import Field, ColumnPolicy
from .rb_model import ld, merge

READ = ("M", "C", "MS", "CS", "CSH")
ACTION = ("history", "center", "marginal", "paired", "adjacent", "angular")


class Link(NamedTuple):
    post: torch.Tensor
    forecast: torch.Tensor
    last: torch.Tensor
    age: torch.Tensor
    center: torch.Tensor

    def field(self):
        return Field(*self[:4])

    def truncated(self):
        return Link(*(v.detach() for v in self))


def risk_parts(b, truth, mask):
    """Warm, missing low band only. Units match field_steps.observation_risk."""
    x = b.post[:, :, 0]
    c = b.center[:, 0, 0]
    e = c - ld(truth)[:, 0]
    r = x.mean(1) - c
    parts = torch.stack((e.square(), (e+r).square(), x.var(1)/x.size(1),
                         r.square(), 2*e*r), 1)
    return (parts * (~mask[:, None, None])).sum((2, 3)) / (
        (~mask).sum(1, keepdim=True) * c.size(1))


def summary(b, arm):
    if arm not in READ:
        raise ValueError(arm)
    x = b.post[:, :, 0]
    point = x.mean(1) if arm.startswith("M") else b.center[:, 0, 0]
    return point, x.std(1, unbiased=False) if "S" in arm else torch.zeros_like(point)


class Readout(nn.Module):
    def __init__(self, source, arm):
        super().__init__()
        self.reader = deepcopy(source).requires_grad_(True)
        self.arm = arm
        # Both smoothing heads see detached inputs. Neither changes the common backbone.
        if arm == "CS":
            self.sham = deepcopy(self.reader.smooth)

    def forward(self, y, mask, b, old, delay, control=False):
        if old is not None and self.arm == "CSH":
            old = old._replace(h=torch.zeros_like(old.h))
        s, _, pred, (nu, dist) = self.reader(y, mask, summary(b, self.arm), old, False)
        late = sham = None
        if delay and old is not None:
            prev = old.truncated()
            late = self.reader.refine(prev, s.truncated(), nu.detach(), dist)
            if control and self.arm == "CS":
                # The next mask was decided before any next-frame value was observed.
                v = torch.cat((prev.h, torch.zeros_like(prev.h), ld(prev.image),
                               torch.zeros_like(nu), mask[:, None, None].expand_as(dist), dist), 1)
                g, u = self.sham(v).chunk(2, 1)
                sham = torch.where(prev.mask[:, None], prev.obs, prev.image + merge(g.sigmoid()*u))
        return s, late, pred, sham


def signed_power(f):
    """Off-diagonal mean covariance squared for four conditionally iid draws.
    For coupled draws this is just a symmetric contrast, with no unbiasedness claim.
    """
    a,b,c,d = f.unbind(1)
    acc = 0.
    for u in ((a-b)*(c-d),(a-c)*(b-d),(a-d)*(b-c)):
        acc = acc + u*(u.sum(-1,keepdim=True)-u)
    return acc/(12*(f.size(-1)-1))


def naive_power(f):
    z = (f-f.mean(1,keepdim=True)).transpose(1,2)/(f.size(1)-1)**.5
    gram = z @ z.transpose(-1,-2)
    return ((z*(gram @ z)).sum(2)-z.square().sum(2).square())/(f.size(-1)-1)


def features(b, level):
    n = ACTION.index(level)
    x, f = b.post[:, :, 0], b.forecast[:, :, 0]
    p, q = b.center[:, 0, 0], b.center[:, 1, 0]
    channels = [b.last[:, 0], b.last[:, 1].abs()]
    if n >= 1:
        channels.extend((p, q))
    if n >= 2:
        a, c = x-x.mean(1, keepdim=True), f-f.mean(1, keepdim=True)
        channels.extend((x.mean(1)-p, f.mean(1)-q, x.std(1, unbiased=False),
                         f.std(1, unbiased=False)))
    if n >= 3:
        channels.append(10*(a*c).mean(1))
    if n >= 4:
        channels.append(10*(c*F.pad(c[..., :-1], (1, 0))).mean(1))
    if n >= 5:
        channels.append(1000*signed_power(f))
    channels.extend([torch.zeros_like(p)]*(11-len(channels)))
    v = torch.stack(channels, 1)
    return F.adaptive_avg_pool2d(v, (7, v.size(-1))).flatten(1, 2)


class Ranker(ColumnPolicy):
    def __init__(self, spec, level):
        super().__init__(spec)
        self.level = level

    def forward(self, b):
        v = torch.cat((features(b, self.level), b.age[:, None]/32,
                       self.position.expand(len(b.age), -1, -1)), 1)
        return self.net(v)[:, 0].float()


class Linked(nn.Module):
    """field_test.Online compatible. No path from private memory to plan()."""
    def __init__(self, engine, reader=None, policy=None):
        super().__init__()
        self.spec = engine.spec
        self.flow = engine.flow
        self.policy = engine.policy if policy is None else policy
        self.reader = engine.reader if reader is None else reader

    def receive(self, y, mask, old, memory, eps, indices, delayed):
        b, ctx = self.flow(y, mask, None if old is None else old.field(), eps, indices)
        state = Link(*b, ctx[2])
        z = state if isinstance(self.reader, Readout) else b.post[:, :, 0]
        s, late, pred, _ = self.reader(y, mask, z, memory, delayed)
        return state, s, late, pred, ctx
