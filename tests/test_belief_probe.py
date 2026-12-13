import unittest
import numpy as np
import torch
from cognitive_ultrasound.belief_probe import inspect
from cognitive_ultrasound.student_flow import StudentFlow


def fixture(n=6):
    rng = np.random.default_rng(24)
    frames = rng.normal(size=(n, 112, 112, 1)).astype("f")
    m = np.zeros((n, 112), bool)
    m[:, ::8] = True
    return (
        dict(
            posterior=rng.normal(size=(n, 2, 112, 112)).astype("f"),
            mask=m,
            next_action=m,
            raw_scores=rng.random(m.shape).astype("f"),
            measurements=frames[..., 0].transpose(0, 2, 1)[m].reshape(n, 14, 112),
        ),
        frames,
    )


class TestProbe(unittest.TestCase):
    def test_no_leak(self):
        torch.set_num_threads(2)
        a, f = fixture()
        model = StudentFlow("a-large", stable=True).eval()
        r, t = inspect(model, a, f, "case", torch.device("cpu"), True)
        self.assertIn("nfe4_rms", r)
        self.assertTrue((t["mask"].sum(1) == 14).all())
        f[3:] *= -1
        a["measurements"][3:] *= -1
        a["posterior"][1:] *= -2
        _, u = inspect(model, a, f, "case", torch.device("cpu"), True)
        np.testing.assert_array_equal(t["mask"][:4], u["mask"][:4])
        np.testing.assert_array_equal(t["chart"][:3], u["chart"][:3])
