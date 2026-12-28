"""Causal four-particle acquisition and predictive dual readout at the native DAS grid."""
import torch
from torch import nn

from cognitive_ultrasound.field_model import FieldSpec, ConditionalField, ColumnPolicy
from cognitive_ultrasound.rb_dual import State, Dual
from cognitive_ultrasound.rb_cold import interpolate
from meas27.adapter import selected
from meas28.actions import Experiment, Interactions
from .pack import H, W, BUDGETS


class Memory(State):
    __slots__ = ()

    def stopped(self):
        return Memory(*(v.detach() for v in self))


def fold(x, factor):
    return torch.cat([x[:, :, i::factor] for i in range(factor)], 1).contiguous(
        memory_format=torch.channels_last)


class Native(Experiment):
    enforce_measured = True
    fixed_reader = False
    mr = False

    def __init__(self, k, features, plan, height=H):
        nn.Module.__init__(self)
        if k not in BUDGETS or features not in ('env', 'iq') or plan not in ('score', 'set'):
            raise ValueError((k, features, plan))
        self.height, self.width, self.rf_budget = height, 0, k
        self.features = features
        self.spec = FieldSpec(height, W, k)
        self.flow = ConditionalField('fresh_TD', self.spec)
        self.policy = ColumnPolicy(self.spec)
        self.policy._non_persistent_buffers_set.update(['position', 'cold_mask'])
        self.reader = Dual('predict', depth_bins=self.spec.bins)
        # Match the capacity and initialization of the two input encoders.
        # Both see the envelope. Only IQ has access to the measured phase.
        self.e_flow = nn.Sequential(nn.Conv2d(8, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 24, 1))
        self.e_reader = nn.Conv2d(4, 32, 3, padding=1)
        self.interact = Interactions() if plan == 'set' else None

    def observation(self, x):
        return x[:, 0]*2 - 1

    @staticmethod
    def reference(x, masks):
        # Identical measurements. Never access unobserved values, including at the boundaries.
        a = x[:, :, 0].flatten(0, 1)
        m = masks.flatten(0, 1)
        return interpolate(torch.where(m[:, None], a, 0.), m).reshape_as(x[:, :, 0])

    def receive(self, obs, m, previous, state, eps, idx, delay, labels=None, clock=None, has_next=None):
        obs = selected(obs, m)
        a = obs[:, 0]
        y = torch.where(m[:, None], self.observation(obs), 0.)
        channels = obs[:, 1:] if self.features == 'iq' else torch.stack((a, a.square()), 1)
        ef = self.e_flow(fold(channels, 4))
        b, ctx = self.flow(y, m, previous, eps, idx, labels, clock, has_next, evidence=ef)
        # The shared runner reports images on [0,1]. Dual internally operates on signed intensities.
        er = self.e_reader(fold(channels, 2))
        old = None if state is None else state._replace(image=state.image*2 - 1)
        new, late, pred, _ = self.reader(y, m, b.post[:, :, 0].detach(), old, delay, evidence=er)
        image = torch.where(m[:, None], a, (new.image+1)*.5)
        memory = Memory(*new._replace(image=image))
        if late is not None:
            late = torch.where(state.mask[:, None], state.image, (late+1)*.5)
        return b, memory, late, (pred+1)*.5, None, ctx
