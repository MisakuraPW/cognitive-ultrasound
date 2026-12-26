import unittest
import torch
from .actions import select_set,Experiment,marginal
from meas27.training import run_sequence,train_batch
from meas27.adapter import Transfer,selected

class Acquisition(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(18)

    def test_pair(self):
        score=torch.tensor([[.7,.6,.5,.3]])
        pair=torch.zeros(1,4,4)
        pair[0,0,1]=pair[0,1,0]=-.4
        m=select_set(score,pair,torch.zeros_like(score,dtype=torch.bool),2)
        self.assertEqual(m.tolist(),[[True,False,True,False]])
        v=Experiment.exchange_logits((score,pair),m,torch.tensor([[2,1,3]]))
        torch.testing.assert_close(v,torch.tensor([[.5,.2,.3]]))
        # Diminishing returns are learnable, not sign constrained.
        pair[0,0,1]=.6
        self.assertEqual(select_set(score,pair,~m&False,2).tolist(),[[True,True,False,False]])

    def test_zero_pair(self):
        a=Transfer(False)
        b=Experiment('tech','set')
        b.load_state_dict(a.state_dict(),strict=False)
        x=torch.rand(5,1,6,160,140)
        r=run_sequence(a,x,56)
        s=run_sequence(b,x,56)
        self.assertTrue(torch.equal(r[3],s[3]))
        torch.testing.assert_close(r[0],s[0])
    def test_closed(self):
        for d,mode,w in [('tech','rich',140),('tech','set',140),('tech','focusset',140),
                         ('tue','richset',80),('mri','score',121),('mri','set',121)]:
            with self.subTest(domain=d,arm=mode):
                mr=d=='mri'
                net=Experiment(d,mode,'ref04' if mr else None)
                if mr:self.assertFalse(hasattr(net,'reader'))
                opt=torch.optim.AdamW(net.parameters(),lr=.0006)
                x=torch.rand(5,2,6,net.height,w,dtype=torch.complex64 if mr else torch.float32)*.25
                y=torch.rand(5,2,net.height,w)
                lens=torch.tensor([5,4])
                net.configure(w)
                if net.interact is not None: before=net.interact.relative.clone().detach()
                for e in (1,4):
                    vals,k=train_batch(net,opt,x,y,lens,e,24,0,1,1,True,3)
                    self.assertEqual(int(vals[-1]),9)
                    self.assertTrue(torch.isfinite(vals).all())
                if net.interact is not None:
                    self.assertTrue(torch.any(net.interact.relative!=before))
                if net.rich:self.assertTrue(net.extra[-1].weight.abs().sum()>0)
                a,l,_,m,_=run_sequence(net,x,234)
                self.assertTrue((m.sum(2)==((w+3)//4 if mr else (10 if w==80 else 18))).all())
                self.assertTrue((~net.required|m).all())
                v=x.clone()
                v[1]=selected(x[1],m[1])+selected(x[1]*7,~m[1])
                a1,l1,_,m1,_=run_sequence(net,v,234)
                self.assertTrue(torch.equal(a,a1) and torch.equal(l,l1) and torch.equal(m,m1))
                v[2:]=0.
                a2,l2,_,m2,_=run_sequence(net,v,234)
                self.assertTrue(torch.equal(a2[:2],a[:2]) and torch.equal(m2[:3],m[:3]))
                if mr:self.assertTrue(torch.equal(l,a))
