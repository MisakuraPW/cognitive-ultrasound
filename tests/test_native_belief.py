import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cognitive_ultrasound.native_belief import (
    Belief, NativeSystem, PhaseValue, all_actions, jump, mask_of, features, low, reveal, rng_noise,
    split_depth, join_depth,
)
from cognitive_ultrasound.native_evaluate import Live, diagnostics, per_case, paired
from cognitive_ultrasound.native_train import bank, validate, run_batch, groups, order, fit, fit_value
from cognitive_ultrasound.rb_matched import cohort
from unittest.mock import patch


class NativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.d = torch.device("cpu")

    def setUp(self):
        torch.manual_seed(13)
        self.r = torch.Generator().manual_seed(4)
        self.flow = NativeSystem()
        self.head = PhaseValue()
        self.x = torch.rand(2, 4, 112, 112) * 2 - 1
        self.m = mask_of(jump(0, 2, self.d))
        self.e = rng_noise(self.x, self.r)

    def test_identity(self):
        self.assertEqual(groups(), {k:v for k,v in
                         zip(("train","val","test"), [cohort()[1][key] for key in ("train","dev","test")])})
        self.assertEqual(len(set(sum(groups().values(), []))), 1624)
        a = order(20, 64, self.r, self.d)
        self.assertTrue((a[:, 0] == 0).all())
        self.assertTrue((a.reshape(-1, 8).sort(1).values == torch.arange(8)).all())
        torch.testing.assert_close(join_depth(split_depth(self.x)), self.x)

    def test_only_measured_enter(self):
        x = self.x[:, 0]
        z = x.masked_fill(~self.m[:, None], 80.)
        a = self.flow.receive(x, self.m, None, None, self.e, 0)
        b = self.flow.receive(z, self.m, None, None, self.e, 0)
        for p,q in zip(a[0] + a[1], b[0] + b[1]):
            self.assertTrue(torch.equal(p,q))
        c = self.flow.receive(z, self.m, None, None, -self.e, 0)[0]
        self.assertGreater(float((a[0].current.detach() - c.current.detach()).abs().mean()), 1e-4)
        self.assertTrue(torch.equal(low(x)[self.m[:, None].expand(-1,56,-1)],
                                    a[0].current[:,0][self.m[:, None].expand(-1,56,-1)]))
        p = a[0]
        perm = [1, 3, 0, 2]
        q = Belief(p.current[:,perm],p.future[:,perm],*p[2:])
        torch.testing.assert_close(features(p), features(q), atol=1e-6, rtol=1e-6)

    @torch.no_grad()
    def test_exact_counterfactual(self):
        f = self.flow.eval()
        b = s = None
        for t in range(2):
            m = mask_of(jump(t, 2, self.d))
            b,s,*_ = f.receive(reveal(self.x[:,t],m),m,b,s,self.e,t)
        old = [v.clone() for v in b+s]
        now, lag = all_actions(f,b,s,self.x[:,2],self.x[:,1],self.e,2)
        for p,q in zip(old,b+s):
            self.assertTrue(torch.equal(p,q))
        for phase in (0,2,5,7):
            m = mask_of(torch.tensor([phase,phase]))
            _, new, u, pred, _ = f.receive(self.x[:,2],m,b,s,self.e,2)
            def risk(y,v):
                return (y-v).square().mean((1,2))
            torch.testing.assert_close(now[:,phase],risk(pred,self.x[:,2])-risk(new.image,self.x[:,2]))
            torch.testing.assert_close(lag[:,phase],risk(s.image,self.x[:,1])-risk(u,self.x[:,1]))

    def test_update_finite_and_private_reader(self):
        optimizer = torch.optim.AdamW(self.flow.parameters())
        values, steps = run_batch(self.flow,optimizer,self.x,torch.tensor([4,3]),self.r)
        self.assertEqual(int(values[-1]),7)
        self.assertEqual(steps,1)
        for net in (self.flow.belief, self.flow.reader):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None),0)
        self.assertTrue(torch.isfinite(values).all())
        states = bank(self.flow, list(self.x), self.d, 234)
        self.assertEqual(states[1].shape,(2,8,2))
        self.assertTrue(all(np.isfinite(validate(self.flow,list(self.x),self.d,self.head))))

    def test_online(self):
        model, policy = self.flow.eval(), self.head.eval()
        live = Live(model,policy,self.d,False)
        live.adaptive = True
        live.reset("fake")
        ix = live.plan()
        with self.assertRaises(RuntimeError):
            live.plan()
        with self.assertRaises(ValueError):
            live.receive(ix.flip(0),self.x[0,0].T[ix])
        with self.assertRaises(ValueError):
            live.receive(ix,torch.full((14,112),float("nan")))
        first,_ = live.receive(ix,self.x[0,0].T[ix])
        copy = first.clone()
        video = torch.cat([self.x[0],self.x[1],self.x[0,:2]],0)
        result = per_case(live,video,"fake",1)
        self.assertEqual(sorted(result["active"]["phases"][:8]),list(range(8)))
        self.assertTrue(torch.equal(copy,first))
        for arm,case in result.items():
            self.assertEqual(len(case["rows"]),2)
            for row in case["rows"]:
                self.assertEqual(row["lines"],14)
                self.assertEqual(row["projection"],0)
        audit = diagnostics(model,policy,[video,video[:7]],0,self.d)
        self.assertTrue(all(r["oracle_margin"] >= 0 for r in audit))
        self.assertTrue(all(r["local_mse"] >= 0 for r in audit))
        self.assertEqual(paired([0.,1.,-1.],"a","b")["difference"],0)

    def test_two_stage_lock_and_restore(self):
        # Integration check on artificial movies, never mistaken for the official run.
        with tempfile.TemporaryDirectory() as folder, patch("cognitive_ultrasound.native_train.EPOCHS",2), \
             patch("cognitive_ultrasound.native_train.VALUE_EPOCHS",2):
            out = Path(folder)
            train = list(self.x)
            for i in range(2):
                model = NativeSystem()
                f = fit(model, train, train, out, self.d, "test", False)
                p = fit_value(PhaseValue(), model, train, train, out, self.d, "generated")
                if i:
                    self.assertEqual(f, fo)
                    self.assertEqual(p, po)
                fo, po = f, p


if __name__ == "__main__":
    unittest.main()
