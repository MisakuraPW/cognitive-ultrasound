"""Transport beliefs on their own grid. Actions and the dual reader always live on physical rays."""
import json
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from cognitive_ultrasound.field_model import Engine, Field, ConditionalField, ColumnPolicy, FieldSpec, pack, unpack
from cognitive_ultrasound.rb_cold import interpolate
from cognitive_ultrasound.rb_dual import Dual
from cognitive_ultrasound.rb_model import ld, merge
from meas27.adapter import Transfer, selected
from meas28.mrbench import cold
from tech30.native import Memory
from tech30.pack import BUDGETS, H, W, sha

ECHO = '1f5d258a8968079b6994268b3aee8099afc2f69d8eaf9b60e85d680e695619df'
CONFIG = {
    'A': ('native', False, False),
    'B': ('square', False, False),
    'C': ('depth', False, False),
    'D': ('depth', True, False),
    'E': ('depth', True, True),
    'F': ('depth', False, True),
}


def weights(path):
    info = json.loads(path.with_name('locked.json').read_text())
    if sha(path) != ECHO or info['sha256'] != ECHO or info['epoch'] != 22:
        raise ValueError('EchoNet 2088389 lock mismatch')
    cp = torch.load(path, map_location='cpu', weights_only=True)
    if cp['epoch'] != 22 or cp['selection'] != info['selection']:
        raise ValueError('wrong checkpoint')
    check = Engine('fresh_TD')
    check.load_state_dict(cp['net'], strict=True)
    if any(not torch.isfinite(p).all() for p in check.parameters()):
        raise ValueError('non-finite EchoNet parameters')
    return {k: p.detach() for k, p in check.named_parameters()}


def initialize(net, source):
    dst = dict(net.named_parameters())
    inherited = {k for k in dst if not k.startswith('reader.residual.')}
    if inherited != set(source) or len(inherited) != 93 or sum(v.numel() for v in source.values()) != 385915:
        raise ValueError('incomplete TD transfer')
    with torch.no_grad():
        for k, p in source.items():
            if dst[k].shape != p.shape:
                raise ValueError(k)
            dst[k].copy_(p)
    # Source depth indices and cold mask are NOT parameters. Regenerate them at target resolution.
    if any(not torch.equal(dst[k], v) for k, v in source.items()):
        raise ValueError('parameter copy')


class SquareState(NamedTuple):
    post: torch.Tensor
    forecast: torch.Tensor
    last: torch.Tensor
    age: torch.Tensor
    real_last: torch.Tensor
    real_age: torch.Tensor

    def truncated(self):
        return SquareState(*(v.detach() for v in self))


class VirtualField(ConditionalField):
    """Only exact coincidences get hard projection. Fractional evidence is a soft innovation.

    Let A lift 112 latent rays to 140 observed coordinates. Back-project
    m*(y-A p) with A^T and normalize by max(A^T m,1). Colliding physical
    observations can influence one cell but cannot turn into duplicate reads.
    """
    def __init__(self, spec):
        super().__init__('fresh_TD', spec)
        mat = F.interpolate(torch.eye(spec.width)[None], W, mode='linear', align_corners=True)[0].T
        self.register_buffer('lift', mat.contiguous(), persistent=False)
        self.register_buffer('coincident', mat.eq(1).float(), persistent=False)

    def apply_matrix(self, x, a):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return x.float() @ a

    def project(self, observed, mask, old):
        b = len(observed)
        if old is None:
            fill = interpolate(observed.flatten(0, 1), mask.repeat_interleave(2, 0))
            prior = F.interpolate(fill, size=self.spec.width, mode='linear', align_corners=True)
            prior = prior.reshape(b, 2, self.spec.bins, self.spec.width)
        else:
            prior = old.forecast.mean(1)
        mass = self.apply_matrix(mask.float(), self.lift)
        residual = torch.where(mask[:, None, None], observed-self.apply_matrix(prior, self.lift.T), 0.)
        back = self.apply_matrix(residual, self.lift)/mass[:, None, None].clamp_min(1.)
        exact = self.apply_matrix(mask.float(), self.coincident).bool()
        anchors = self.apply_matrix(observed, self.coincident)
        guess = torch.where(exact[:, None, None], anchors, (prior+back).clamp(-1., 1.))
        return prior, guess, mass.clamp_max(1.), exact

    def prepare(self, y, mask, old, evidence=None):
        prior, z, conf = evidence
        n, _, h, w = z.shape
        c = conf[:, None, None]
        obs = c*z
        if old is None:
            previous, spread = prior, torch.zeros_like(z)
            age, last = y.new_full((n, w), 32.), torch.zeros_like(z)
        else:
            previous, spread = old.post.mean(1), old.forecast.std(1, unbiased=False)
            age, last = old.age, old.last
        delta = z-prior
        base = prior+F.conv2d(delta, self.kernel, padding=(0, 4), groups=2).float()
        coord = self.depth.expand(n, 1, h, w)
        feat = torch.cat([obs, c.expand_as(coord), last, (age[:, None, None]/32).expand_as(coord),
                          coord, torch.full_like(coord, float(old is None)), prior, previous, spread,
                          delta, base], 1)
        out = self.encoder(pack(feat).contiguous(memory_format=torch.channels_last))
        shift = unpack(out[:, :8]).reshape(n, 2, 2, h, w).float()
        ctr = (base[:, None]+shift).clamp(-1.4, 1.4)
        ctr = torch.stack([torch.lerp(ctr[:, 0], z, c), ctr[:, 1]], 1)
        return ctr, out[:, 8:], prior, base, age, last, z

    def infer(self, y, m, prev, eps, idx, labels, clock, nxt):
        real = ld(y)
        prior, z, conf, exact = self.project(real, m, prev)
        b, ctx = self(y, exact, prev, eps, idx, labels, clock, nxt, evidence=(prior, z, conf))
        last = torch.zeros_like(z) if prev is None else prev.last
        age = torch.full_like(conf, 32.) if prev is None else prev.age
        rl = torch.zeros_like(real) if prev is None else prev.real_last
        ra = torch.full_like(m, 32., dtype=y.dtype) if prev is None else prev.real_age
        state = SquareState(b.post, b.forecast, torch.lerp(last, z, conf[:, None, None]),
                            (1.-conf)*(age+1).clamp_max(32.), torch.where(m[:, None, None], real, rl),
                            torch.where(m, 0., (ra+1.).clamp_max(32.)))
        return state, ctx, exact


class ResidualDual(Dual):
    """Keep the inherited branch intact. Blend its estimate with measured-ray interpolation."""
    def __init__(self, bins):
        super().__init__('predict', depth_bins=bins)
        self.residual = nn.Sequential(nn.Conv2d(25, 24, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(24, 4, 3, padding=1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, y, m, z, state, delayed):
        cur, late, pred, aux = super().forward(y, m, z, state, delayed)
        interp = ld(interpolate(y, m))
        diff = ld(cur.image)-interp
        extra = torch.cat([cur.h, interp, diff, ld(pred)-interp, cur.mu[:, None],
                           cur.sd[:, None], aux[1]], 1)
        gate, fix = self.residual(extra).float().chunk(2, 1)
        result = merge(interp+torch.sigmoid(gate-1.)*diff+fix)
        return cur._replace(image=torch.where(m[:, None], y, result)), late, pred, aux


class Adapted(Transfer):
    enforce_measured, fixed_reader, mr = True, False, False

    def __init__(self, arm, k, height=H):
        nn.Module.__init__(self)
        if k not in BUDGETS:
            raise ValueError(k)
        mode, residual, self.adapt = CONFIG[arm]
        self.arm, self.height, self.width = arm, height, W
        self.spec = FieldSpec(height, W, k)
        self.low = FieldSpec(height if mode == 'native' else 112, 112 if mode == 'square' else W, k)
        self.square = mode == 'square'
        self.flow = VirtualField(self.low) if self.square else ConditionalField('fresh_TD', self.low)
        self.policy = ColumnPolicy(self.spec)
        self.policy.cold_mask.copy_(cold(W, k, False)[None])
        self.reader = ResidualDual(height//2) if residual else Dual('predict', depth_bins=height//2)
        self.register_buffer('required', torch.zeros(1, W, dtype=torch.bool), persistent=False)

    def configure(self, w):
        if w != W:
            raise ValueError('physical width changed')

    def noise(self, batch, seed, fit):
        k = self.spec.particles+int(fit)
        d = self.flow.depth.device
        g = torch.Generator(device=d).manual_seed(seed)
        # Draw action randomness before differently shaped fields for pairing across arms.
        draw = torch.rand(batch, W, device=d, generator=g)
        rand = torch.rand(batch, W, device=d, generator=g)
        idx = torch.randint(4, (batch, k), device=d, generator=g)
        tau = torch.rand(batch, device=d, generator=g)
        eps = torch.randn(batch, k, 2, 2, self.low.bins, self.low.width, device=d, generator=g)
        return eps, idx, tau, rand, draw

    def choose(self, previous, rand, explore=False):
        if self.square and previous is not None:
            previous = Field(self.flow.apply_matrix(previous.post, self.flow.lift.T),
                             self.flow.apply_matrix(previous.forecast, self.flow.lift.T),
                             previous.real_last, previous.real_age)
        return super().choose(previous, rand, explore)

    def depth(self, y):
        if y.size(-2) == self.low.height:
            return y
        return F.adaptive_avg_pool2d(y[:, None], (self.low.height, W))[:, 0]

    def supervision(self, targets):
        # Full frames enter only the supervised target, never receive/choose at inference.
        y = self.depth(targets*2-1)
        if self.square:
            y = F.interpolate(y, self.low.width, mode='linear', align_corners=True)
        return ld(y)

    @staticmethod
    def reference(x, masks):
        a = x[:, :, 0].flatten(0, 1)
        m = masks.flatten(0, 1)
        return interpolate(torch.where(m[:, None], a, 0.), m).reshape_as(x[:, :, 0])

    def receive(self, obs, m, previous, state, eps, idx, delay, labels=None, clock=None, has_next=None):
        a = selected(obs, m)[:, 0]
        y = torch.where(m[:, None], a*2-1, 0.)
        reduced = self.depth(y)
        if self.square:
            b, ctx, mask = self.flow.infer(reduced, m, previous, eps, idx, labels, clock, has_next)
            z = self.flow.apply_matrix(b.post[:, :, 0].detach(), self.flow.lift.T)
        else:
            b, ctx = self.flow(reduced, m, previous, eps, idx, labels, clock, has_next)
            mask, z = m, b.post[:, :, 0].detach()
        if z.size(2) != self.spec.bins:
            z = F.interpolate(z, (self.spec.bins, W), mode='bilinear', align_corners=False)
        old = None if state is None else state._replace(image=state.image*2-1)
        new, late, pred, _ = self.reader(y, m, z, old, delay)
        image = torch.where(m[:, None], a, (new.image+1)*.5)
        memory = Memory(*new._replace(image=image))
        if late is not None:
            late = torch.where(state.mask[:, None], state.image, (late+1)*.5)
        return b, memory, late, (pred+1)*.5, None, (ctx, mask)
