import unittest
import numpy as np
from .events import Events, plan, Q
from .coupling import tables, actual, rank_template, cells

class Coupling(unittest.TestCase):
    def test_continuous_permutation_and_tie(self):
        rng=np.random.default_rng(23)
        z=rng.normal(size=(1001,6))
        a,v,_=rank_template(z,rng)
        b,u,_=rank_template(z[rng.permutation(len(z))],rng)
        np.testing.assert_allclose(a,b)
        np.testing.assert_allclose(v,u)
        c,_,_=rank_template(z.round(),rng)
        np.testing.assert_allclose(c.sum(-2),1)
        np.testing.assert_allclose(c.sum(-1),1)
    def test_no_peeking(self):
        rng=np.random.default_rng(23); n=60000
        tr=Events(rng.normal(size=(n,4,112)).astype('f'),[100]*600,0,plan(26,0))
        ev=Events(rng.normal(size=(300,4,112)).astype('f'),[100]*3,0,plan(26,0))
        m=tables(tr,False,23)
        pre=cells(ev,False,m['level'])[1][0]
        ev.data[3:5]+=100
        self.assertEqual(cells(ev,False,m['level'])[1][0],pre)
        x,names=actual(ev,False,m,np.ones((ev.n,2)),24)
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue((x[:,names.index('old')]==1).all())
    def test_reversal(self):
        rng=np.random.default_rng(2)
        n=5000
        x,y=rng.normal(size=(2,n))
        for z,expected in ((x,0),(y,1)):
            h,v,_=rank_template(np.column_stack((x,y,z)),rng)
            gain=np.einsum('atij,tj->ati',h,v[2:]).var(-1).ravel()
            self.assertEqual(int(gain.argmax()),expected)
            self.assertTrue(gain.max()>.75 and gain.min()<.02)
