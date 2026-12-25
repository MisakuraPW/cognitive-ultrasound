import unittest
import numpy as np
from cognitive_ultrasound import theory01_real as r, theory01_exact as e


class Check(unittest.TestCase):
    def test_exact(self):
        for m in ('static','period','random','modes','individual'):
            rows,_=e.tree(m,[1,2,0,1])
            for z in rows:
                self.assertLess(z['error'],1e-12)
                self.assertGreaterEqual(z['predictable_gap'],-1e-12)
                if z['sensors']==0:
                    self.assertLess(z['U2'],1e-24)
                if m=='static':
                    self.assertEqual(z['motion2'],0.)

    def test_data(self):
        n=np.array([9,19,14,12])
        s=r.streams(n)
        a=r.features(np.random.default_rng(3).uniform(-1,1,(sum(n),112,112)).astype('f'))[:,0]
        for u,c in r.SITES:
            self.assertEqual(len(set(r.B+[c,u])),15)
            for k in ('dynamic','static','dynamic_random','static_random'):
                x=r.history(a,n,s,u,c,k,9)
                b=a.copy()
                b[:,r.IX[u]]=90
                b[9:]=100
                xx=r.history(b,n,s,u,c,k,9)
                for v,w in zip(x[0],xx[0]):
                    np.testing.assert_equal(v[:7],w[:7])
                if k=='dynamic':
                    np.testing.assert_equal(x[0][0][:7],a[1:8,r.IX[c]])
                if k.startswith('static'):
                    np.testing.assert_equal(x[1],x[2])
                ref=r.fit(x,s[1],n)
                out,_=r.evaluate(x,ref,s[1],n)
                for h in r.STAT:
                    p=h+'_'
                    for arm in r.OUT:
                        l=p+arm+'_'
                        np.testing.assert_allclose(out[l+'total'],out[p+'D2']+out[l+'U2']+out[l+'cross'],atol=1e-12)
                        self.assertLess(abs(out[l+'var_gap'].mean()),1e-12)
                        self.assertLess(abs(out[l+'cross'].mean()),1e-12)
                    np.testing.assert_allclose(out[p+'extra_gain'],out[p+'context13_mse']-out[p+'plus14_mse'],atol=1e-12)

    def test_compat(self):
        from cognitive_ultrasound.localprobe_data import design
        n=np.array([14])
        x=np.random.default_rng(1).normal(size=(14,112,112)).astype('f')
        for site,(u,c) in enumerate(r.SITES[:2]):
            z=r.history(r.features(x)[:,0],n,r.streams(n),u,c,'dynamic',1)[0]
            np.testing.assert_allclose(np.stack(z[:3],1),design(r.extract(x),site,'main'),atol=2e-7)
