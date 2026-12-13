import unittest
import numpy as np
from cognitive_ultrasound.belief_cache import (
    describe,
    kernels,
    transport,
    rollout,
    fields,
    basis,
)


class TestCache(unittest.TestCase):
    def test_unordered_and_recursive(self):
        rng = np.random.default_rng(11)
        p = rng.normal(size=(20, 2, 112, 112)).astype("f")
        mask = np.zeros((20, 112), bool)
        mask[:, ::8] = True
        a = dict(
            posterior=p,
            mask=mask,
            measurements=rng.normal(size=(20, 14, 112)).astype("f"),
            raw_scores=rng.random((20, 112)),
        )
        row, fit = describe(a, None)
        w = transport(p, 1)
        p[::2] = p[::2, ::-1]
        self.assertAlmostEqual(w, transport(p, 1))
        for k, x in fields(a).items():
            fit[k] = basis(x.reshape(len(x), -1))
        v, _ = describe(a, fit)
        self.assertAlmostEqual(v["step_hold_free"], v["step_overwrite_free"])
        self.assertLessEqual(v["dmean_transfer5"], row["dmean_pc5"] + 1e-5)
        self.assertEqual(len(kernels(fit["g"], fit["v"])["k9"]), 9)

    def test_no_hidden_measurements(self):
        mu = np.zeros((5, 112, 112))
        mask = np.zeros((4, 1, 112), bool)
        y = np.ones((4, 112, 112))
        _, x = rollout(mu, mask, y, np.ones(9))
        self.assertFalse(x.any())
