"""History, sparse residual and noise controls for the sequence flow."""
import torch
from torch import nn

from .echo_sequence_flow import EchoSequenceFlow
from .sequence_belief import SequenceFlow, align, line_features


class DriftUpdate:
    def set_correction(self, mode):
        self.correction = mode
        if mode in ("residual", "combined"):
            self.residual_adapter = nn.Conv2d(1, self.channels, 3, stride=4, padding=1)
            nn.init.zeros_(self.residual_adapter.weight)
            nn.init.zeros_(self.residual_adapter.bias)

    def conditioned(self, measurement, mask, history, noise, reset_source, past_valid):
        source, condition = super().conditioned(measurement, mask, history, noise, reset_source, past_valid)
        mode = getattr(self, "correction", "control")
        if mode not in ("residual", "adaptive", "combined") or history is None:
            return source, condition

        b, k, t, c, h, w = source.shape
        with torch.no_grad():
            # Compare eight real depth-bin means with the previous prediction of
            # this physical frame, exclusively on actually acquired columns.
            previous = self.forecast_lines(history[:, :, 2].flatten(0, 1))
            previous = previous.reshape(b, k, 16, 112) * self.feature_std + self.feature_mean
            known = mask[:, :, 0, :][:, None]
            residual = (line_features(measurement)[:, None, :8] - previous[:, :, :8]) * known
            magnitude = residual.abs().sum((1, 2, 3)) / (
                mask[:, 0, 0, :].sum(1).clamp_min(1) * k * 8
            )
            reliability = (magnitude / 0.20).clamp(0, 1)

        active = ~torch.as_tensor(reset_source, device=source.device, dtype=torch.bool).expand(b)
        validity = condition[-1]
        if mode in ("adaptive", "combined"):
            weakness = reliability[:, None, None, None, None, None]
            aligned = align(history) * validity
            history_weight = 1 - 0.6 * weakness
            noise_std = 0.1 + 0.35 * weakness
            adaptive = (aligned * history_weight + noise * noise_std) * validity
            source = torch.where(active[:, None, None, None, None, None], adaptive, source)
            obs, old_summary, flags, _ = condition
            weight = torch.where(active, history_weight.reshape(b), 1.0)
            condition = (obs, old_summary * weight[:, None, None, None], flags, validity)
        if mode in ("residual", "combined"):
            # Broadcast each measured-bin residual back only within its own depth
            # band, and learn a small write to the current latent slot.
            residual = residual.repeat_interleave(14, dim=2).reshape(b*k, 1, 112, 112)
            delta = self.residual_adapter(residual).reshape(b, k, c, h, w)
            delta = delta * active[:, None, None, None, None]
            source = source + torch.stack((torch.zeros_like(delta), delta, torch.zeros_like(delta)), dim=2)
        return source, condition


class LocalDriftFlow(DriftUpdate, SequenceFlow):
    pass


class EchoDriftFlow(DriftUpdate, EchoSequenceFlow):
    pass


def decode_endpoint(model, state, slot=1):
    current = state[:, 0, slot]
    return model.codec.decoder(current * model.latent_std + model.latent_mean)
