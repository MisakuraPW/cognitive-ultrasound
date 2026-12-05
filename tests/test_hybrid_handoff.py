from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cognitive_ultrasound import hybrid_casl
from cognitive_ultrasound.hybrid_bridge import Handoff, acquire, acquire_case, loss
from cognitive_ultrasound.hybrid_casl import replay
from cognitive_ultrasound.hybrid_contract import rotation, sample
from cognitive_ultrasound.sequence_drift import LocalDriftFlow


def test_official_accepts_cli_path_and_passes_string_preset(tmp_path, monkeypatch):
    def build(config):
        assert type(config["checkpoint"]) is str
        assert config["checkpoint"] == str(tmp_path)
        return SimpleNamespace(jax=SimpleNamespace(
            config=SimpleNamespace(update=lambda *_: None),
        ))

    monkeypatch.setattr(hybrid_casl, "Adapter", build)
    hybrid_casl.Official(tmp_path)


def test_handoff_keeps_parent_means_and_only_bridge_gets_gradients():
    torch.set_num_threads(2)
    torch.manual_seed(4)
    bridge = Handoff()
    model = LocalDriftFlow(8, 4, 8).requires_grad_(False).eval()
    parents = torch.randn(2, 2, 4, 28, 28)
    noise = torch.randn_like(parents)
    context = torch.randn(2, 4, 28, 28)
    state = bridge(parents, context, noise)
    assert state.shape == (2, 4, 3, 4, 28, 28)
    assert not state[:, :, 0].any()
    torch.testing.assert_close(state[:, ::2, 1], parents)
    torch.testing.assert_close(state[:, :, 2].unflatten(1,(2,2)).mean(2), parents)
    assert not torch.equal(state[:, 0, 2], state[:, 1, 2])
    distribution, latent = loss(model, bridge, (parents, context, context, torch.zeros(2,16,112)), noise)
    (distribution + 0.1*latent).backward()
    assert bridge.predict[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())


def cold_for(frames):
    initial = np.zeros(112, dtype=bool)
    initial[::8] = True
    return dict(mask=initial, measurement=sample(frames[0], initial),
                resume_posterior_samples=np.zeros((2,112,112,3), dtype=np.float32),
                prediction=frames[0].copy(), seed=31, valid=np.array([False,False,True]))


def test_acquire_discards_unseen_pixels_and_commits_before_the_frame(monkeypatch, tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(18)
    rng = np.random.default_rng(36)
    frames = rng.uniform(-1, 1, (5,112,112,1)).astype(np.float32)
    model = LocalDriftFlow(8,4,8).requires_grad_(False).eval()
    model.set_correction("residual")
    original = cold_for(frames)
    monkeypatch.setattr(model.codec.decoder, "forward", lambda *_: pytest.fail("Unexpected full image decode"))
    bridge = Handoff()
    device = torch.device("cpu")
    archive = tmp_path / "cold.npz"
    np.savez(archive, **original)
    values = acquire_case(model, bridge, frames, archive, "case", device, audit=True)
    action, y = values["mask"], values["measurement"]
    np.testing.assert_array_equal(y, np.where(action[:,None,:,None], frames, 0))
    changed = np.where(action[:,None,:,None], frames, -frames)
    again = acquire(model, bridge, changed, original, "case", device)
    np.testing.assert_array_equal(action, again["mask"])
    changed[2:] *= -1
    later = acquire(model, bridge, changed, original, "case", device)
    np.testing.assert_array_equal(action[:3], later["mask"][:3])
    assert len(values["action_seconds"]) == len(frames)-2


def test_backend_accepts_only_archived_measured_values():
    frames = np.ones((4,112,112,1), dtype=np.float32)
    cold = cold_for(frames)
    masks = np.stack([rotation(cold["mask"], i) for i in range(len(frames))])
    values = np.stack([sample(frame, mask) for frame,mask in zip(frames,masks)])

    class Offline:
        adapter = None
        def __init__(self):
            self.adapter = self
            self.calls = []
        def restore(self, values):
            assert values is cold
        def step(self, y, mask, *, force):
            assert force
            self.calls.append(mask.copy())
            return y, None, None, 0.35

    model = Offline()
    output, times, wall = replay(model, cold, masks, values)
    np.testing.assert_array_equal(output[1:], values[1:])
    np.testing.assert_array_equal(np.stack(model.calls), masks[1:])
    np.testing.assert_array_equal(times, [0.35,0.35,0.35])
    corrupted = values.copy()
    corrupted[2,:,~masks[2],:] = .1
    with pytest.raises(ValueError, match="saved measured"):
        replay(model, cold, masks, corrupted)
