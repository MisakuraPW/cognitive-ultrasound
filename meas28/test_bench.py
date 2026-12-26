import unittest
import torch
from .mrbench import controls,check,unmask,packmask,cold,rollout
from meas27.adapter import Transfer,line_signal
from meas27.training import run_sequence

class Benchmark(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
    def test_budgets(self):
        for w in [104,110,112,120,121,126,132,136,144,150,156,165,168,176,180,208]:
            k=(w+3)//4
            for vd in (True,False):
                m=controls(w,8,11,vd,'cpu')
                check(m,k)
                n=Transfer(True);n.configure(w)
                self.assertTrue(torch.equal(n.policy.cold_mask[0],m[0]))
                self.assertTrue(torch.equal(m,unmask(packmask(m),dict(frames=8,width=w,lines=k),'cpu')))
    def test_independent(self):
        m=Transfer(True).eval()
        m.signal=lambda z:line_signal(z,True)
        x=torch.randn(5,1,4,128,121,dtype=torch.complex64)
        a=rollout(m,x,101)
        b=run_sequence(m,x,101)[3]
        self.assertTrue(torch.equal(a,b[:,0]))
        x[2:]=0
        self.assertTrue(torch.equal(rollout(m,x,101)[:3],a[:3]))
