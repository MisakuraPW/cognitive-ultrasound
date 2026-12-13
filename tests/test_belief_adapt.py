import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from cognitive_ultrasound.student_flow import StudentFlow
from cognitive_ultrasound.belief_adapt import (
    Adapted,
    trajectory_loss,
    reveal,
    Corpus,
    config,
)
from cognitive_ultrasound.student_train import acquire
from cognitive_ultrasound.student_clips import training_noise, train_round
from cognitive_ultrasound.fast_belief.runner import load


class TestAdapt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(82)
        cls.f0 = StudentFlow("a-large", stable=True)
        cls.prior = cls.f0.state_dict()

    def test_training_uses_measured_only(self):
        frames = torch.rand(6, 2, 112, 112)
        m = torch.zeros((6, 2, 112), dtype=torch.bool)
        m[:, :, ::8] = True
        p = torch.rand(6, 2, 2, 112, 112)
        b = (frames * m[:, :, None], m, p, torch.rand(6, 2, 112))
        noise = training_noise(dict(seed=9, batch=2, warmup=2, supervised=3), 15, "cpu")
        for kind in ("f1", "f2", "m7"):
            model = Adapted(kind, self.prior)
            losses = trajectory_loss(model, frames, b, noise, 2)
            losses[0].backward()
            self.assertTrue(torch.isfinite(losses).all())
            self.assertTrue(
                all(
                    torch.isfinite(w.grad).all()
                    for w in model.parameters()
                    if w.requires_grad
                )
            )
            self.assertIsNone(model.score_features[0].weight.grad)
            if kind == "f2":
                self.assertGreater(model.local.weight.grad.abs().sum().item(), 0)

    def test_equivalence_and_causality(self):
        rng = np.random.default_rng(98)
        f = rng.normal(size=(9, 112, 112, 1)).astype("f")
        masks = np.zeros((1, 112), bool)
        masks[:, ::8] = True
        a = dict(
            seed=12,
            mask=masks,
            posterior=rng.normal(size=(1, 2, 112, 112)).astype("f"),
            measurements=f[:1, :, ::8, 0].transpose(0, 2, 1),
        )

        def trace(model, video=f, name="case"):
            return acquire(model.eval(), video, a, name, 2, torch.device("cpu"))["mask"]

        ref = trace(self.f0)
        for k in ("f1", "f2", "m7"):
            model = Adapted(k, self.prior)
            first = trace(model)
            if k != "m7":
                np.testing.assert_array_equal(first, ref)
            else:
                np.testing.assert_array_equal(first, trace(model, name="changed"))
            np.testing.assert_array_equal(
                first, trace(model, np.where(first[:, None, :, None], f, np.nan))
            )
            other = f.copy()
            other[4:] *= -1
            np.testing.assert_array_equal(first[:5], trace(model, other)[:5])

    def test_bounded_local_velocity(self):
        model = Adapted("f2", self.prior)
        m = torch.zeros((1,112), dtype=torch.bool)
        m[:,::8] = True
        x = torch.ones(1,112,112)
        prior = torch.zeros(1,4,784,8)
        with torch.no_grad():
            model.local.weight.fill_(20.)
            _, delta = model.context(x,m,prior)
            self.assertEqual(delta.abs().max().item(), .25)
            _, hidden = model.context(x.masked_fill(~m[:,None],1e8),m,prior)
            torch.testing.assert_close(hidden,delta)
            _, zero = model.context(x*0,m,prior)
            self.assertFalse(zero.any())

    def test_plan(self):
        names = [str(i) for i in range(1024)]
        c = dict(
            pool_cases=128,
            groups=dict(train=names),
            files={n: dict(count=80) for n in names},
            clip_config=dict(seed=4071, validation_interval=512, updates_per_epoch=512),
        )
        c["clip_config"] = config(c)
        with Corpus(Path("."), c, Path(".")) as dataset:
            draws = [p for i in range(512) for p in dataset.plan(i)]
            self.assertEqual(len(draws), 4096)
            self.assertTrue(
                all(sum(n == m and t == 0 for m, t in draws) >= 1 for n in names)
            )
            self.assertEqual(dataset.plan(522), dataset.plan(522))

    def test_restore(self):
        class Tiny:
            config = dict(
                validation_interval=2,
                max_updates=4,
                learning_rate=0.01,
                supervised=8,
                batch=8,
                warmup=4,
            )

        def delta(m, opt, c, i, d):
            opt.zero_grad(set_to_none=True)
            m(torch.ones(1, 2)).sum().backward()
            opt.step()
            return [0.0] * 5

        def init():
            return torch.nn.Linear(2, 1)

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            m = init()
            train_round(m, Tiny(), out, torch.device("cpu"), 1, {}, update_fn=delta)
            save = load(out / "last.pt")
            self.assertEqual(save["state"]["updates"], 2)
            self.assertTrue(save["optimizer"]["state"])
            (out / "validation").mkdir()
            (out / "validation/1.json").write_text("{}")
            train_round(
                init(), Tiny(), out, torch.device("cpu"), 2, {}, update_fn=delta
            )
            self.assertEqual(load(out / "last.pt")["state"]["updates"], 4)
