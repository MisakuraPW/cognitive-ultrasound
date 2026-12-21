import unittest
import numpy as np
import torch
from cognitive_ultrasound import rb_cross as c
from cognitive_ultrasound.rb_model import Reader
from cognitive_ultrasound.rb_live import StudentFlow,Strategy


class CrossTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(123)

    def test_jump_no_belief(self):
        x=torch.randn(5,112,112)
        reader=Reader("bwmem").eval()
        y,m,t=c.bw_run(reader,x)
        np.testing.assert_array_equal(m[1:],c.mask_jump(len(x)))
        self.assertTrue((m.sum(1)==14).all())
        x2=x.clone()
        x2[~torch.tensor(m)[:,None].expand_as(x)]=33
        z,mm,_=c.bw_run(reader,x2,forced=torch.tensor(m))
        np.testing.assert_array_equal(y,z)
        self.assertGreater(t["steady_ms"],0)
        self.assertEqual(c.evaluate(x.numpy(),y,m,y[0])["projection"],0)
        with self.assertRaises(ValueError):
            c.validate(m[:,::-1],x,m[0])

    def test_shared_z0_no_hidden_access(self):
        nets=StudentFlow("a-large",stable=True).eval(),Strategy("score").eval(),Reader("bfmem").eval()
        lag=c.Lag().eval()
        torch.nn.init.normal_(lag.body[-1].weight,0,.01)
        x=torch.randn(5,112,112)
        m=torch.tensor(c.mask_jump(6))
        a=dict(mask=m.numpy(),z=np.random.default_rng(42).normal(size=(1,4,56,112)).astype("f"),
               y=c.reveal(x[:1],m[:1]).numpy())
        y,l=c.assimilate(nets,lag,a,"example",x,m)
        x[~m[:,None].expand_as(x)]=88
        x[-1]=4
        y2,l2=c.assimilate(nets,lag,a,"example",x,m)
        np.testing.assert_array_equal(y[:-1],y2[:-1])
        np.testing.assert_array_equal(l[:-2],l2[:-2])
        self.assertGreater(abs(y[-1]-y2[-1]).max(),0)
        self.assertGreater(abs(l[-2]-l2[-2]).max(),0)

    def test_estimands(self):
        v=c.effects([1,3,4,8])
        self.assertEqual(v["interaction"],2)
        self.assertEqual(v["read_average"]+v["acquire_average"],v["total"])
        q={k:2 for k in c.METRICS}
        self.assertEqual(c.native_warm(q,dict.fromkeys(c.METRICS,0),4)["psnr"],8/3)
        x=np.zeros((2,112,112),dtype="f")
        q,info=c.timeline(x,c.mask_jump(3),np.ones_like(x[0]))
        self.assertEqual(info["zero_pixels"],2*112*14)
        self.assertEqual(info["cold_mismatch"],112*14)
