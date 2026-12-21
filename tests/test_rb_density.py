import unittest
import numpy as np
import torch
from cognitive_ultrasound import rb_density as d
from cognitive_ultrasound.rb_live import StudentFlow,Strategy,Reader


class DensityTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(12)
        self.static=d.transform(torch.rand(1,112),d.kernel("cpu"))

    def test_inverse_and_edges(self):
        x=torch.zeros(1,56,112)
        x[...,0]=1.
        self.assertEqual(float(d.rms(x)[0,-1]),0.)
        w=d.transform(torch.stack([torch.zeros(112),torch.ones(112),torch.rand(112)**10]),d.kernel("cpu"))
        for t in range(1,33):
            a=d.plan(w,t)
            torch.testing.assert_close(a[:2],(torch.arange(112)%8==3*(t-1)%8).expand(2,-1))
            self.assertTrue((a.sum(1)==14).all())
        z=torch.randn(1,4,56,112)
        torch.testing.assert_close(d.rms(z),d.rms(z[:,[3,1,0,2]]))

    def test_first_block_and_masking(self):
        for rule in d.RULES:
            a,b=[d.Rhythm(rule,self.static) for _ in range(2)]
            for t in range(1,18):
                m=a.action(t)
                self.assertTrue(torch.equal(b.action(t),m))
                if t<=8:self.assertTrue(torch.equal(m[0],torch.arange(112)%8==3*(t-1)%8))
                z=torch.randn(1,4,56,112)
                y=torch.randn(1,112,112)
                a.observe(y,m,z)
                b.observe(torch.where(m[:,None],y,777.),m,z)
            self.assertEqual(len(a.maps),3)

    def test_real_recurrence(self):
        nets=StudentFlow("a-large",stable=True).eval(),Strategy("score").eval(),Reader("bfmem").eval()
        lag=d.Lag(1).eval()
        x=np.random.default_rng(17).normal(size=(12,112,112)).astype("f")
        m=(np.arange(112)[None]%8==5)
        a=dict(z=np.zeros((1,4,56,112),"f"),mask=m,y=x[:1]*m[:,None],label=x)
        runs={r:d.run(nets,lag,a,"case",r,self.static) for r in d.RULES}
        rows=d.compare(runs,x,x[0],0)
        self.assertEqual(len(rows),5)
        self.assertEqual(rows[0]["changed"],0)
        self.assertTrue(all(r["projection"]==0 for r in rows))
        x[9:]*=-1
        u,v,mm,_=d.run(nets,lag,a,"case","mean",self.static)
        np.testing.assert_array_equal(u[:9],runs["mean"][0][:9])
        np.testing.assert_array_equal(v[:8],runs["mean"][1][:8])
        np.testing.assert_array_equal(mm,runs["mean"][2])
