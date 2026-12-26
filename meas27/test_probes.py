import unittest
import numpy as np
from .events import plan, CENTERS, Events, features, summary
from . import paired

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=np.random.default_rng(32).normal(size=(80*14,4,112)).astype('f')
        cls.lengths=np.full(80,14)
    def test_geometry(self):
        for p in CENTERS:
            for w in (0,1):
                spec=plan(p,w)
                self.assertEqual(len(set(spec['S']+spec['A'])),14)
                self.assertEqual(len(set(spec['S']+spec['B'])),14)
                self.assertFalse(set(spec['target'])&set(spec['S']+spec['A']+spec['B']))
                e=Events(self.x,self.lengths,0,spec)
                self.assertTrue(np.array_equal(e.t[:11],np.r_[2:12,16]))
                self.assertTrue(np.allclose(np.bincount(e.video,weights=e.w),1))
    def test_decision_clock(self):
        spec=plan(26,False); x=self.x.copy()
        a=Events(x,self.lengths,0,spec)
        x=x.copy();x[3:5]+=100; b=Events(x,self.lengths,0,spec)
        for i in range(3):
            self.assertTrue(np.array_equal(features(a.hist)[i][0],features(b.hist,features(a.hist)[3])[i][0]))
        self.assertFalse(np.array_equal(paired.packet(a,slice(0,1),'A'),paired.packet(b,slice(0,1),'A')))
        x=self.x.copy();x[3,:,spec['B']]+=100;b=Events(x,self.lengths,0,spec)
        self.assertTrue(np.array_equal(paired.packet(a,slice(0,1),'A'),paired.packet(b,slice(0,1),'A')))
    def test_e7(self):
        for wide in [False,True]:
            e=Events(self.x,self.lengths,0,plan(26,wide))
            fold=e.video%2
            d=paired.decoders(e,fold)
            m=paired.train_decisions(e,fold,d,0)
            l=paired.residuals(e,d,0)
            for h in range(4):
                a,n,b=paired.eval_decisions(e,m,l,h,1)
                self.assertTrue(np.isfinite(a).all())
                self.assertTrue(np.allclose(a[:,n.index('past')]-a[:,n.index('latest')],
                                            a[:,n.index('benefit_a')]+a[:,n.index('benefit_b')]))
                self.assertIn('past-latest',summary(a,n,None,paired.PAIRS)['paired'])

if __name__=='__main__':unittest.main()
