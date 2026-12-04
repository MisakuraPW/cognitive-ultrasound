"""Native EchoLVFM backbone + 4f4 VAE with causal sparse conditioning."""
import importlib.util

import torch
import yaml
from torch import nn

from .sequence_belief import SequenceFlow


class EchoCodec(nn.Module):
    def __init__(self, assets):
        super().__init__()
        from diffusers import AutoencoderKL

        self.vae, info = AutoencoderKL.from_pretrained(
            assets / "vae", local_files_only=True, output_loading_info=True, use_safetensors=True,
        )
        if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Incomplete public VAE load: {info}")
        config = self.vae.config
        if (config.in_channels, config.out_channels, config.latent_channels) != (3, 3, 4):
            raise ValueError("Expected the published RGB 4f4 VAE")
        stats = torch.load(assets / "camus_scaling.pt", map_location="cpu", weights_only=True)
        self.register_buffer("mu_camus", stats["mean"].float().reshape(4, 1, 1))
        self.register_buffer("std_camus", stats["std"].float().reshape(4, 1, 1).clamp_min(1e-6))
        self.requires_grad_(False).eval()

    def encoder(self, frame):
        z = self.vae.encode(frame.expand(-1, 3, -1, -1)).latent_dist.mean
        return (z * 0.1080 - self.mu_camus) / self.std_camus

    def decoder(self, z):
        z = (z * self.std_camus + self.mu_camus) / 0.1080
        return self.vae.decode(z).sample.mean(1, keepdim=True).clamp(-1, 1)


class EchoSequenceFlow(SequenceFlow):
    def __init__(self, assets, *, pretrained):
        super().__init__(codec_width=8, channels=4, width=32)
        from safetensors.torch import load_file

        self.codec = EchoCodec(assets)
        spec = importlib.util.spec_from_file_location("echolvfm_frozen_source", assets / "model.py")
        if spec is None or spec.loader is None:
            raise ValueError("Missing pinned EchoLVFM source")
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        config = yaml.safe_load((assets / "linear.yaml").read_text(encoding="utf-8"))["model"]
        if config["type"] != "unet" or config["init"] != dict(
            sample_size=28, in_channels=9, out_channels=4, num_frames=32
        ):
            raise ValueError("Unexpected pinned linear backbone configuration")
        self.velocity = upstream.UNet3D(**config["init"], **config["kwargs"])
        self.known_context = nn.Conv2d(32, 12, 1)
        self.context_gain = nn.Parameter(torch.tensor(0.5))
        self.global_token = nn.Parameter(torch.zeros(1, 1, 1))
        self.loaded_tensors = 0
        self.backbone_tensors = len(self.velocity.state_dict())
        if pretrained:
            weights = load_file(assets / "linear.safetensors")
            unused = set(weights) - {f"model.{k}" for k in self.velocity.state_dict()}
            if not unused.issubset({"null_ehs", "model.null_ehs"}):
                raise ValueError(f"Unexplained checkpoint entries: {sorted(unused)}")
            subset = {k.removeprefix("model."): v for k, v in weights.items() if k not in unused}
            self.velocity.load_state_dict(subset, strict=True)
            self.loaded_tensors = len(subset)
            if self.loaded_tensors != self.backbone_tensors:
                raise ValueError("Public backbone load coverage is incomplete")

    def field(self, state, s, condition):
        obs, history, _, validity = condition
        b, k, t, c, h, w = state.shape
        # The three slots are the only temporal context. True EF is unavailable.
        known = (self.known_context(obs) + self.context_gain * history).reshape(b, t, c, h, w)
        known = known * validity[:, 0]
        valid_plane = validity[:, 0].expand(b, t, 1, h, w)
        known = torch.cat((known, valid_plane), dim=2).permute(0, 2, 1, 3, 4)
        known = known.repeat_interleave(k, dim=0)
        x = state.flatten(0, 1).permute(0, 2, 1, 3, 4)
        velocity = self.velocity(x=x, timestep=s.repeat_interleave(k),
                                 encoder_hidden_states=self.global_token.expand(b*k, 1, 1),
                                 cond_image=known)
        return velocity.permute(0, 2, 1, 3, 4).reshape_as(state) * validity
