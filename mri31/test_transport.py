"""CPU invariants for whole-cine policies and both from-scratch training paths."""
from dataclasses import replace
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from .run import norm, decode_mask
from .transport import Schedule, System, gaussian, line_features, receive
from .run_transport import assess, check_split, epoch_plan, train, training_loss


def model(redraw=False):
    return System(redraw, width=8, policy=12, reader=8, cascades=1, cg=1)


class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(726)
        self.net = model()
        self.g = torch.tensor([[.75, .7, .7, .94]])
        self.b = Schedule(144, 4, 9)
        self.raw = torch.randn(10, 1, 3, 13, 144, dtype=torch.complex64)
        _, y, _ = norm(self.raw, self.b)
        self.data = y[:, 0]

    @torch.no_grad()
    def path(self, data=None, budget=None):
        return list(self.net.acquire(self.data if data is None else data,
                                    self.g, budget or self.b, 65))

    def test_budget(self):
        for r, beats, lines in ((1, 16, 144), (4, 4, 36), (8, 2, 18), (16, 1, 9)):
            schedule = Schedule(144, r, 9)
            self.assertEqual((schedule.beats, schedule.k), (beats, lines))
        self.assertEqual(Schedule(144, 4, 6).beats, 6)
        self.assertEqual(Schedule(144, 8, 6).beats, 3)
        for w in (104, 110, 112, 120, 121, 126, 132, 136, 144, 150, 156, 165, 168, 176, 180, 208):
            for r in (4, 8, 16):
                b = Schedule(w, r)
                self.assertEqual(b.beats, 16//r)
                self.assertEqual(b.k, b.q*b.beats)
                self.assertGreaterEqual(b.k*r, w)
                self.assertLess((b.k-b.q)*r, w)
                self.assertAlmostEqual(b.info()["actual_R"], w/b.k)
        with self.assertRaises(ValueError):
            Schedule(145, 1, 9)
        with self.assertRaises(ValueError):
            Schedule(145, 4, -1)

    def test_10_phases_9_lines_prefix_and_one_cold_start(self):
        with patch("mri31.transport.gaussian", wraps=gaussian) as draw:
            path = self.path()
            self.assertEqual(draw.call_count, 1)
        self.assertEqual(len(path), 4)
        used = torch.zeros(10, 144, dtype=torch.bool)
        for i, point in enumerate(path, 1):
            tape = point.tape
            self.assertTrue((tape.last.sum(1) == 9).all())
            self.assertEqual(int(tape.last.sum()), 90)
            self.assertEqual(int(tape.mask.sum()), 90*i)
            self.assertFalse((tape.last & used).any())
            used |= tape.last
            self.assertTrue(torch.equal(tape.mask, used))
            self.assertTrue(torch.equal(tape.obs, self.data*used[:, None, None]))
            self.assertEqual(tuple(point.belief.particles.shape), (10, 4, 13, 144))
            if i > 1:
                inputs = self.net.flow.prepare(tape, path[i-2].belief, 999)
                self.assertIs(inputs.source, path[i-2].belief.particles)
                self.assertEqual(inputs.steps, 2)
        for r in (8, 16):
            short = self.path(budget=Schedule(144, r))
            for a, b in zip(short, path):
                self.assertTrue(torch.equal(a.tape.mask, b.tape.mask))
                self.assertTrue(torch.equal(a.belief.particles, b.belief.particles))
        with self.assertRaises(ValueError):
            receive(self.data, path[0].tape.mask, 9, path[0].tape)
        with self.assertRaises(ValueError):
            self.net.flow.prepare(path[1].tape, None, 4)

    @torch.no_grad()
    def test_no_leak_and_late_phase_informs_first(self):
        trace = self.path()
        for i in range(1, len(trace)):
            old = trace[i-1]
            # Perturb even the lines about to be returned. Plans must not move.
            y = torch.where(old.tape.mask[:, None, None], self.data, self.data+7.)
            altered = self.path(y)
            self.assertTrue(torch.equal(altered[i].action.scores, trace[i].action.scores))
            self.assertTrue(torch.equal(altered[i].tape.mask, trace[i].tape.mask))
            self.assertFalse(torch.equal(altered[i].belief.particles, trace[i].belief.particles))
        # An already returned line from the last phase affects the next plan at phase zero.
        y = self.data.clone()
        y[-1, :, :, trace[1].tape.last[-1]] += .5
        other = self.path(y)
        self.assertTrue(torch.equal(trace[1].action.scores, other[1].action.scores))
        self.assertFalse(torch.equal(trace[2].action.scores[0], other[2].action.scores[0]))
        unseen = torch.where(trace[-1].tape.mask[:, None, None], self.data, torch.nan)
        a, fit = self.net.reconstruct(trace[-1])
        b, alt = self.net.reconstruct(self.path(unseen)[-1])
        self.assertTrue(torch.equal(a, b) and torch.equal(fit, alt))
        m = trace[-1].tape.mask[:, None, None]
        self.assertEqual(torch.where(m, fit[:, 0]-self.data, 0.).abs().max().item(), 0.)

    @torch.no_grad()
    def test_joint_hypotheses_and_redraw(self):
        old, now = self.path()[:2]
        p = old.belief.particles
        def features(z):
            return line_features(old.tape, replace(old.belief, particles=z), self.g)
        torch.testing.assert_close(features(p), features(p.flip(1)), atol=2e-5, rtol=2e-5)
        z = p.clone()
        z[2] = z[2].flip(0)
        torch.testing.assert_close(p.mean(1), z.mean(1))
        torch.testing.assert_close(p.std(1), z.std(1))
        self.assertGreater((features(p)-features(z)).abs().max().item(), 1e-3)
        flow = model(True).flow
        a = flow.prepare(now.tape, old.belief, 5)
        b = flow.prepare(now.tape, old.belief, 4)
        self.assertFalse(torch.equal(a.source, b.source))
        self.assertFalse(torch.equal(a.source, p))

    def test_all_gradients_and_no_reader_during_acquisition(self):
        point, _ = self.net.cold(self.data, self.b, 17)
        point.belief.particles.retain_grad()
        first = point.belief
        with patch.object(self.net.reader, "forward", side_effect=AssertionError):
            for _ in range(3):
                point, _ = self.net.step(self.data, point, self.g, 9, 17, draw=123)
        g, = torch.autograd.grad(point.action.logp[0], self.net.planner.unary.weight)
        self.assertGreater(g.abs().max().item(), 0)
        self.net.reconstruct(point)[0].mean().backward()
        self.assertTrue((first.particles.grad.abs().sum((0, 2, 3)) > 0).all())

    def test_training_and_full_test(self):
        raw = self.raw[:5, :, :, :, :49]
        for redraw in (False, True):
            net = model(redraw)
            for r in (16, 8, 4):
                b = Schedule(49, r)
                net.zero_grad(set_to_none=True)
                loss, terms = training_loss(net, raw, self.g, b, 29, 2 if r != 16 else None, 4)
                loss.backward()
                self.assertTrue(torch.isfinite(terms).all())
                for section in (net.flow.velocity.out[-1], net.reader, *([net.planner.unary] if r != 16 else [])):
                    grads = [p.grad for p in section.parameters() if p.grad is not None]
                    self.assertTrue(all(torch.isfinite(x).all() for x in grads))
                    self.assertGreater(sum(x.abs().sum() for x in grads).item(), 0.)
        row = dict(width=49, scanner="synthetic", view="sax", key="id", group="s", averages=1)
        with patch("mri31.run_transport.batches", return_value=[([row], raw, self.g)]):
            stats, records = assess(self.net, None, [row], "cpu", testing=True)
        self.assertEqual(len(stats), 3)
        self.assertEqual([r["readouts"] for r in records], [20, 40, 80])
        for r in records:
            self.assertEqual(r["dc"], 0.)
            for j in r["path"]:
                self.assertEqual(int(decode_mask(j["new_mask"], b, "cpu").sum()), 20)

    def test_epoch_and_splits(self):
        rows = [dict(key=str(i), width=144, frames=10, group=str(i)) for i in range(12)]
        for ep in range(1, 9):
            plan = epoch_plan(rows, ep)
            self.assertEqual(len({x[0]["key"] for x in plan}), len(rows))
            self.assertEqual({x[1].r for x in plan}, {16, 8, 4})
        split = dict(train=rows[:8], val=rows[8:10], test=rows[10:])
        self.assertEqual(check_split(split)["train"], [8, 8, 80])
        with self.assertRaises(ValueError):
            check_split(dict(split, val=rows[7:10]))

    def test_end_to_end_epoch_lock_before_test(self):
        import copy
        raw = self.raw[:4, :, :, :, :49]
        def row(key):
            return dict(width=49, key=key, group=key, frames=4, averages=1,
                        view="sax", scanner="synthetic")
        split = dict(train=[row("a"), row("b")], val=[row("v")], test=[row("t")])
        saved = {}
        def batches(folder, jobs, dev):
            for item in jobs:
                if item[0]["key"] == "t":
                    self.assertIn("lock.json", saved)
                yield item, raw, self.g
        def write(obj, path):
            saved[path.name] = copy.deepcopy(obj)
        with (patch("mri31.run_transport.batches", batches),
              patch("mri31.run_transport.EPOCHS", 1),
              patch("mri31.run_transport.sha", return_value="hash"),
              patch("mri31.run_transport.save", write),
              patch("mri31.run_transport.dump", lambda p,x: write(x,p)),
              patch("mri31.run_transport.torch.load", lambda p,**kw: saved[p.name]),
              patch("builtins.print")):
            train(self.net, Path("mocked-outputs"), split, {}, torch.device("cpu"))
        self.assertEqual(saved["ok.json"]["updates"], 2)
        self.assertEqual(saved["ok.json"]["records"], 3)
        self.assertEqual([a["key"] for a in saved["test.json"]], ["t"]*3)
