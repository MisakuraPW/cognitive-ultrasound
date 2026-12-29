"""Check all lines and conditioning against native complex synthetic cine data."""
import unittest
from unittest.mock import patch

import torch

from .run import encode_mask, norm
from .run_transport import assess, compare_budgets, epoch_plan, training_loss
from .transport import Horizon, Schedule, System


def build(opening=False):
    torch.manual_seed(811)
    return System(width=8, policy=16, reader=8, cascades=1, cg=1,
                  budgeted=True, flexible_start=opening)


class HorizonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(823)
        self.raw = torch.randn(10, 1, 2, 12, 144, dtype=torch.complex64)
        self.meta = torch.tensor([[.65, .72, .68, .9]])
        self.row = dict(width=144, scanner="sim", view="sax", key="cine", group="u", averages=1)
        self.seed = 37

    def history(self, net, r, raw=None):
        s = net.protocol(Schedule(144, r))
        _, y, _ = norm(self.raw if raw is None else raw, s)
        return list(net.acquire(y[:, 0], self.meta, s, self.seed))

    def test_state_counts_and_clock_errors(self):
        for r, n in ((16, 1), (8, 2), (4, 4)):
            s = Schedule(144, r)
            self.assertEqual([Horizon.at(s, i).remaining for i in range(n)],
                             list(range(n, 0, -1)))
            with self.assertRaises(ValueError):
                Horizon.at(s, n)
        net = build()
        cold = self.history(net, 16)[0]
        with self.assertRaises(ValueError):
            net.planner(cold.tape, cold.belief, self.meta, 9)
        with self.assertRaises(ValueError):
            net.planner(cold.tape, cold.belief, self.meta, 9, schedule=Schedule(144, 16))
        for w in (104, 110, 112, 120, 121, 126, 132, 136, 144, 150, 156, 165, 168, 176, 180, 208):
            self.assertLess(build(True).protocol(Schedule(w, 16)).acs, Schedule(w, 16).q)

    @torch.no_grad()
    def test_same_belief_and_error_map_can_support_distinct_rankings(self):
        net = build()
        a, b = self.history(net, 8), self.history(net, 4)
        self.assertTrue(torch.equal(a[0].belief.particles, b[0].belief.particles))
        p, q = a[1].action, b[1].action
        self.assertTrue(torch.equal(p.predicted, q.predicted))
        self.assertEqual((p.horizon.remaining, q.horizon.remaining), (1, 3))
        free = ~a[0].tape.mask
        diff = (p.scores[free]-q.scores[free]).view(10, -1)
        self.assertGreater(diff.std(1).mean().item(), 1e-7)
        # Remove budget information deliberately. No branch-specific action
        # or reward should force different selections at a common history.
        for par in net.planner.modulation.parameters():
            par.zero_()
        a, b = self.history(net, 8), self.history(net, 4)
        self.assertTrue(torch.equal(a[-1].tape.mask, b[1].tape.mask))
        self.assertTrue(torch.equal(a[-1].belief.particles, b[1].belief.particles))

    @torch.no_grad()
    def test_opening_paid_before_observing_calibration(self):
        net = build(True)
        s = net.protocol(Schedule(144, 4))
        self.assertEqual(s.acs, 6)
        a = self.history(net, 4)
        # Even returned values in the first sweep cannot determine that plan.
        b = self.history(net, 4, self.raw*-3+1.)
        self.assertTrue(torch.equal(a[0].action.scores, b[0].action.scores))
        self.assertTrue(torch.equal(a[0].tape.mask, b[0].tape.mask))
        self.assertFalse(torch.equal(a[0].belief.particles, b[0].belief.particles))
        core = s.center(10, "cpu")
        self.assertTrue((a[0].tape.mask[core]).all())
        self.assertTrue(((a[0].tape.mask & ~core).sum(1) == 3).all())
        changed = torch.where(a[0].tape.mask[:, None, None, None], self.raw, self.raw+100.)
        c = self.history(net, 4, changed)
        self.assertTrue(torch.equal(a[0].belief.particles, c[0].belief.particles))
        self.assertTrue(torch.equal(a[1].action.scores, c[1].action.scores))
        # The first plan is also allowed to depend on stopping budget.
        x = self.history(net, 16)[0]
        self.assertGreater((x.action.scores[~core]-a[0].action.scores[~core]).std().item(), 1e-7)

    @torch.no_grad()
    def test_all_endpoints_separate_and_no_future_information(self):
        for start in (False, True):
            net = build(start)
            with patch("mri31.run_transport.batches", return_value=[([self.row], self.raw, self.meta)]), \
                 patch.object(net, "acquire", wraps=net.acquire) as acquire:
                stats, records = assess(net, None, [self.row], "cpu", True)
                self.assertEqual([c.args[2].r for c in acquire.call_args_list], [16, 8, 4])
            self.assertEqual(set(stats), {"16", "8", "4"})
            self.assertEqual([r["readouts"] for r in records], [90, 180, 360])
            for item in records:
                sched = net.protocol(Schedule(144, item["requested_R"]))
                _, y, _ = norm(self.raw, sched)
                path = list(net.acquire(y[:, 0], self.meta, sched, item["seed"]))
                self.assertEqual([a["new_mask"] for a in item["path"]],
                                 [encode_mask(p.tape.last[:, None]) for p in path])
                self.assertEqual(item["dc"], 0)
                for pos, point in enumerate(path):
                    self.assertTrue((point.tape.last.sum(1) == 9).all())
                    self.assertTrue((point.tape.mask.sum(1) == (pos+1)*9).all())
                    if start or pos:
                        self.assertEqual(point.action.horizon.remaining, len(path)-pos)
                        self.assertEqual(item["path"][pos]["before_plan"]["completed"], pos)
                    if pos:
                        old = path[pos-1]
                        hidden = torch.where(old.tape.mask[:, None, None], y[:, 0], torch.nan)
                        late, _ = net.step(hidden, old, self.meta, 9, item["seed"], schedule=sched)
                        self.assertTrue(torch.equal(late.action.delta, point.action.delta))
                        self.assertIs(net.flow.prepare(point.tape, old.belief, 0).source,
                                      old.belief.particles)

    def test_counterfactual_gradients_and_budgeted_updates(self):
        for start, r, probe in ((False, 8, 2), (False, 4, 2), (True, 16, 1),
                                (True, 4, 1), (True, 4, 3)):
            net = build(start)
            with patch.object(net.planner, "select", wraps=net.planner.select) as plan:
                loss, logs = training_loss(net, self.raw, self.meta, Schedule(144, r),
                                           self.seed, probe, 7)
            self.assertTrue(torch.isfinite(logs).all())
            loss.backward()
            self.assertTrue(all(c.args[-1].remaining+c.args[-1].completed == 16//r
                                for c in plan.call_args_list))
            self.assertEqual(sum(c.args[3] is not None for c in plan.call_args_list), 2)
            modules = [net.flow, net.reader, net.planner.modulation]
            if probe == 1:
                modules.append(net.planner.start)
            for module in modules:
                mag = sum(p.grad.abs().sum() for p in module.parameters() if p.grad is not None)
                self.assertTrue(torch.isfinite(mag) and mag.item() > 0)
        samples = [epoch_plan([self.row], i, True)[0] for i in range(1, 9)]
        self.assertTrue(all(1 <= probe <= s.beats for _, s, _, probe in samples))
        self.assertTrue(any(probe == 1 and s.beats == 1 for _, s, _, probe in samples))

    @torch.no_grad()
    def test_controlled_replay(self):
        for start in (False, True):
            net = build(start)
            for p in net.planner.modulation.parameters():
                p.zero_()
            with patch("mri31.run_transport.batches", return_value=[([self.row], self.raw, self.meta)]):
                values = compare_budgets(net, None, [self.row], "cpu")["source_macro"]
            self.assertEqual(values["second_overlap_fraction"], 1.)
            for key in ("psnr_4", "psnr_8", "ssim_4", "ssim_8"):
                self.assertEqual(values[key], 0.)
