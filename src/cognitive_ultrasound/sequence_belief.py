"""Causal three-slot flow using a frozen single-frame codec."""
import torch
from torch import nn
from torch.nn import functional as F

from .fast_belief.model import Codec, LinearResize, Residual

PARTICLES = 4
LINES = 14


def align(history):
    return history[:, :, [1, 2, 2]]


def observed(frame, lines):
    mask = lines[:, None, None, :].expand_as(frame)
    return frame.masked_fill(~mask, 0), mask


def line_features(frame):
    gradient = F.pad((frame[..., 1:, :] - frame[..., :-1, :]).abs(), (0, 0, 1, 0))
    return torch.cat([F.avg_pool2d(x, (14, 1)).squeeze(1) for x in (frame, gradient)], dim=1)


def fixed_lines(batch, device, offset=None):
    indices = torch.linspace(0, 111, LINES, device=device).round().long().expand(batch, -1)
    if offset is not None:
        indices = (indices + offset[:, None]) % 112
    return torch.zeros((batch, 112), dtype=torch.bool, device=device).scatter_(1, indices, True)


def choose(scores):
    """CASL radius-two Gaussian downweighting, with stable distinct lines."""
    cols = torch.arange(scores.shape[-1], device=scores.device)
    chosen = torch.zeros_like(scores, dtype=torch.bool)
    for _ in range(LINES):
        best = scores.masked_fill(chosen, -torch.inf).argmax(-1, keepdim=True)
        chosen.scatter_(1, best, True)
        distance = (cols - best).square()
        scores = scores * torch.where(distance <= 4, -torch.expm1(-0.5 * distance.float()), 1.0)
    return chosen


def crps(samples, target):
    """Empirical CRPS, retaining depth-feature and scan-angle axes."""
    return (samples - target[:, None]).abs().mean(1) - (
        samples[:, :, None] - samples[:, None, :]
    ).abs().mean((1, 2)) * 0.5


class SequenceFlow(nn.Module):
    def __init__(self, codec_width=32, channels=16, width=48):
        super().__init__()
        self.channels = channels
        self.codec = Codec(codec_width, channels).requires_grad_(False).eval()
        self.obs = nn.Sequential(nn.Conv2d(2, width, 5, stride=4, padding=2), nn.SiLU())
        self.velocity = nn.Sequential(
            Residual(6 * channels + width + 5, width), Residual(width, width),
            Residual(width, width), nn.Conv2d(width, 3 * channels, 1),
        )
        self.line_head = nn.Sequential(nn.Conv2d(channels, 32, 3, padding=1), nn.SiLU(),
                                       nn.Conv2d(32, 2, 1))
        depth = torch.zeros(8, 28)
        for i in range(8):
            first, end = 28 * i // 8, (28 * (i + 1) + 7) // 8
            depth[i, first:end] = 1 / (end - first)
        self.register_buffer("depth_lift", depth, persistent=False)
        self.register_buffer("angle_lift", LinearResize(28, 112).matrix, persistent=False)
        for name, value in (
            ("latent_mean", torch.zeros(channels, 1, 1)), ("latent_std", torch.ones(channels, 1, 1)),
            ("feature_mean", torch.zeros(16, 1)), ("feature_std", torch.ones(16, 1)),
        ):
            self.register_buffer(name, value)

    @torch.no_grad()
    def encode(self, frame):
        return (self.codec.encoder(frame) - self.latent_mean) / self.latent_std

    def forecast_lines(self, codes):
        # Map 28 depth rows to eight bins while retaining 28 coarse angles.
        x = self.line_head(codes).transpose(-1, -2)
        x = F.linear(x, self.depth_lift).transpose(-1, -2)
        return F.linear(x.flatten(1, 2), self.angle_lift)

    def conditioned(self, measurement, mask, history, noise, reset_source, past_valid):
        past = noise.new_full((noise.shape[0],), float(past_valid))
        valid = torch.stack((past, torch.ones_like(past), torch.ones_like(past)), dim=1)
        validity = valid[:, None, :, None, None, None]
        if history is None:
            aligned = torch.zeros_like(noise)
        else:
            aligned = align(history) * validity
        reset = torch.as_tensor(reset_source, dtype=torch.bool, device=noise.device).expand(noise.shape[0])
        source = torch.where(reset[:, None, None, None, None, None], noise,
                             aligned + 0.1 * noise) * validity
        image_features = self.obs(torch.cat((measurement, mask.float()), dim=1))
        old_summary = aligned.mean(1).flatten(1, 2)
        flags = torch.cat((valid, reset[:, None].float()), dim=1)
        return source, (image_features, old_summary, flags, validity)

    def field(self, state, s, condition):
        obs, history, flags, validity = condition
        batch, size = state.shape[:2]
        clocks = torch.cat((flags, s.reshape(batch, 1)), dim=1)
        clocks = clocks[:, :, None, None].expand(-1, -1, *state.shape[-2:])
        common = torch.cat((obs, history, clocks), dim=1)
        x = torch.cat((state.flatten(2, 3), common[:, None].expand(-1, size, -1, -1, -1)), dim=2)
        return self.velocity(x.flatten(0, 1)).reshape_as(state) * validity

    def integrate(self, source, condition, steps=4):
        state = source
        for i in range(steps):
            s = state.new_full((state.shape[0],), i / steps)
            state = state + self.field(state, s, condition) / steps
        return state

    def next_lines(self, state):
        batch, particles = state.shape[:2]
        predictions = self.forecast_lines(state[:, :, 2].flatten(0, 1)).reshape(batch, particles, 16, 112)
        dispersion = predictions.var(dim=1, unbiased=False).mean(dim=1)
        return choose(dispersion), predictions, dispersion

    @torch.no_grad()
    def decode(self, state, slot, all_particles=False):
        z = state[:, :, slot] if all_particles else state[:, :1, slot]
        images = self.codec.decoder(z.flatten(0, 1) * self.latent_std + self.latent_mean)
        return images.reshape(*z.shape[:2], *images.shape[1:])
