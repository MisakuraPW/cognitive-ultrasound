import os
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import moments as m


class TestConditional(unittest.TestCase):
    def test_law(self):
        rng=np.random.default_rng(81)
        x=rng.normal(size=(500,m.DIM))
        y=rng.normal(size=(500,m.DIM))
        y=x*.7+y*.3
        w=rng.uniform(size=500)
        mu,c=m.mom(y,w)
        self.assertAlmostEqual(m.terms(mu,c).sum(),np.average(m.contrast(y),weights=w))
        _,p=m.mom(x,w)
        a,b=m.stable(p),m.stable(c)
        np.testing.assert_allclose(m.freeze_corr(a,b).diagonal(),b.diagonal())
        for n in (1,2,4):
            r=m.integrate(a,b,n,ot=True)
            np.testing.assert_allclose(r@r.T,b,rtol=1e-8,atol=1e-8)
        np.testing.assert_allclose(m.integrate(a,b,1),0.,atol=1.e-7)

    def test_conditional(self):
        rng=np.random.default_rng(812)
        groups=np.repeat(np.arange(m.M*m.J),128)
        x=rng.normal(size=(len(groups),m.DIM))
        with patch.object(m,'REPS',3):
            p,v,scores,di,err,size=m.conditional(x,rng.random(len(groups)),groups//m.J,groups,44)
        self.assertLess(err,1e-10)
        np.testing.assert_allclose(p['joint'],p['direct_risk'])
        np.testing.assert_allclose(scores["joint"],scores["affine"],atol=1.e-9)

    def test_pair_does_not_peek(self):
        rng=np.random.default_rng(34)
        z=rng.normal(size=(400,1,112)).astype('f')
        ev=m.Events(z,[100]*4,0,m.plan(37,False))
        split=ev.video%2
        models=m.train_readers(ev,split)
        _,new,_,cuts=m.cells(ev,True)
        x=m.packets(ev,models,1)
        z[:,:,ev.plan["B"]]=10
        z[:,:,ev.plan["target"]]=40
        _,other,_,_=m.cells(ev,True,cuts)
        y=m.packets(ev,models,1)
        np.testing.assert_array_equal(other,new)
        np.testing.assert_array_equal(x[:,:m.D],y[:,:m.D])
        self.assertGreater(abs(x-y).max(),0)

    def test_held_out_aggregation(self):
        rng=np.random.default_rng(811)
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'REPS',3):
            out=Path(tmp);(out/"echo").mkdir()
            counts={}
            for split,n in (("train",240),("val",4),("test",6)):
                z=rng.normal(size=(n*110,1,112)).astype('f')
                counts[split]=[n,n*110]
                np.save(out/"echo"/(split+".npy"),z)
                np.save(out/"echo"/(split+"_n.npy"),np.full(n,110))
            with patch.dict(os.environ,M27_ROOT=tmp):
                for wide in (False,True):
                    p=m.one((out,wide,37,0))
                    r=m.report(out,"check",[p],counts)
                    self.assertEqual(r["test"]["cases"],6)
                    self.assertEqual(r["val"]["changed"]["direct_risk"],0.)
