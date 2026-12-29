"""Synthetic multi-coil cine only."""
import unittest
from unittest.mock import patch

import torch

from .beat import BeatBudget, CyclePolicy, acquire_beats, prefix, plan
from .cycle import CycleReader, measured
from .cycle_credit import arms_for, credit_step, evaluate_trace
from .run import Model, norm
from .network import greedy
from .run_cycle import BEAT, assess, epoch_plan, train_one


class BeatTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(481)
        self.raw=torch.randn(10,1,2,12,144,dtype=torch.complex64)
        self.b=BeatBudget(144,4)
        self.ctr,self.y,self.gt=norm(self.raw,self.b)
        self.meta=torch.ones(1,4)
        self.n=Model('wide',width=8,steps=1).eval().requires_grad_(False)
        self.n.policy=CyclePolicy(self.n.policy.requires_grad_(True),8)
        self.r=CycleReader(8,1,1).eval().requires_grad_(False)

    def get(self,probe=None,y=None,b=None,**kwargs):
        return acquire_beats(self.n,self.y if y is None else y,self.meta,
                             b or self.b,63,probe,**kwargs)

    def scores(self,trace):
        return trace.probe.scores(self.n,self.ctr,self.meta,self.b)[0].detach()

    def test_prefix(self):
        tr=self.get()
        self.assertEqual(self.ctr[0].nonzero().flatten().tolist(),list(range(68,77)))
        for r,k in ((16,9),(8,18),(4,36)):
            b=BeatBudget(144,r)
            p=prefix(tr,b)
            self.assertTrue(torch.equal(p.mask,self.get(b=b).mask))
            self.assertTrue((p.mask.sum(-1)==k).all())
            self.assertEqual(p.mask.sum(),10*k)
            used=self.ctr.expand_as(p.mask).clone()
            for a in p.peripheral:
                self.assertTrue((a.sum(-1)==9).all())
                self.assertFalse((a&used).any())
                used|=a
            self.assertTrue(torch.equal(used,p.mask))
        with patch.object(self.n,'update',side_effect=AssertionError):
            self.get(b=BeatBudget(144,16))
        with self.assertRaises(ValueError):
            self.get((0,0),b=BeatBudget(144,16))

    def test_rounding(self):
        for w in range(16,204):
            ends=BeatBudget(w,4).info()['cumulative']
            self.assertEqual(len(set(ends)),4)
            for i,r in [(0,16),(1,8),(3,4)]:
                self.assertEqual(ends[i],(w+r-1)//r)
        with self.assertRaises(ValueError):
            BeatBudget(144,6)
        tr=self.get(b=BeatBudget(137,4),y=self.y[...,:137])
        self.assertTrue((tr.mask.sum(-1)==35).all())

    def test_information(self):
        ref=self.get((0,0))
        pilot=self.ctr.expand_as(ref.mask)
        # Poison even the lines about to be acquired. Scale uses pilot only.
        altered=torch.where(pilot[:,:,None,None],self.raw,999+12j)
        _,z,_=norm(altered,self.b)
        changed=self.get((0,0),z)
        self.assertTrue(torch.equal(ref.peripheral[0],changed.peripheral[0]))
        self.assertTrue(torch.equal(self.scores(ref),self.scores(changed)))
        # Unseen cells of the final tape never enter any decision or the reader.
        z=torch.where(ref.mask[:,:,None,None],self.y,333+99j)
        self.assertTrue(torch.equal(ref.mask,self.get(y=z).mask))
        def decode(y):
            return evaluate_trace(self.n,self.r,y,ref.mask,self.ctr,63,legacy=False)[1:]
        x,fit=decode(self.y)
        self.assertTrue(torch.equal(x,decode(z)[0]))
        self.assertTrue(torch.equal(measured(fit,ref.mask),measured(self.y,ref.mask)))
        for phase in (-1,5):
            z=self.y.clone()
            z[phase,:,:, :,72]+=2+1j
            response=(self.scores(ref)-self.scores(self.get((0,0),z))).abs().max().item()
            self.assertGreater(response,1e-7)
            print('phase',phase%10,'to 0 max score change',response)

    def test_counterfactual(self):
        probe=(1,0)
        ref=self.get(probe)
        event=ref.probe
        replan=greedy(*event.scores(self.n,self.ctr,self.meta,self.b),event.known,27,18)
        self.assertTrue(torch.equal(replan,event.chosen))
        alt=arms_for(ref.probe,5)[:,1]
        with patch('mri31.beat.plan',wraps=plan) as called:
            changed=self.get(probe,override=alt,reference=ref)
            self.assertEqual(called.call_count,1)
        self.assertTrue(torch.equal(changed.mask,self.get(probe,override=alt).mask))
        self.assertTrue(torch.equal(ref.peripheral[0],changed.peripheral[0]))
        self.assertTrue(torch.equal(ref.peripheral[1][1:],changed.peripheral[1][1:]))
        self.assertEqual((ref.peripheral[1]^changed.peripheral[1]).sum(),2)
        self.assertTrue(torch.equal(self.scores(ref),self.scores(changed)))
        with self.assertRaises(ValueError):
            self.get(probe,override=self.ctr)

    def test_grad(self):
        for sweep in range(3):
            self.n.zero_grad(set_to_none=True)
            loss,cost=credit_step(self.n,self.r,self.y,self.gt,self.meta,self.b,63,4,'cycle',(sweep,0))
            self.assertTrue(cost.isfinite().all())
            loss.backward()
            for part in ('local','temporal','fuse','wide'):
                grads=[p.grad for p in getattr(self.n.policy,part).parameters()]
                self.assertTrue(all(g is not None and g.isfinite().all() for g in grads))
                self.assertGreater(sum(g.abs().sum().item() for g in grads),0.)
            print('phase 0 sweep',sweep,'fusion grad',self.n.policy.fuse[0].weight.grad.norm().item())
            for part in (self.n.fm,self.n.reader,self.r):
                self.assertTrue(all(p.grad is None for p in part.parameters()))

    def test_contract(self):
        row=dict(key='dummy',width=144,group='source',averages=2,scanner='synthetic',view='sax')
        for ep in (1,2):
            _,b,n=epoch_plan([row],BEAT,ep)[0]
            self.assertEqual(n,2*ep)
            loss,_=train_one(self.n,self.r,BEAT,ep,row,self.raw,self.meta,b,n)
            self.assertTrue(loss.isfinite())
        with patch('mri31.run_cycle.batches',return_value=[([row],self.raw,self.meta)]):
            val,_=assess(self.n,self.r,BEAT,None,[row],'cpu')
            values,logs=assess(self.n,self.r,BEAT,None,[row],'cpu',testing=True)
        self.assertEqual(val,values)
        self.assertEqual([v['readouts'] for v in logs],[180,360,720])
        self.assertTrue(all(v['dc']==0 for v in logs))
