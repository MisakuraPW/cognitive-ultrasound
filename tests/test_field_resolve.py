import unittest
from pathlib import Path
import torch
from cognitive_ultrasound.field_resolve import Stage, alternatives, benefits
from cognitive_ultrasound.field_steps import sample, execute
from cognitive_ultrasound.field_model import Engine, VARIANTS, masked


class Resolve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(811)

    def test_paths(self):
        x=torch.rand(10,2,112,112)
        n=torch.tensor([8,3])
        for variant in VARIANTS:
            net=Engine(variant)
            q=sample(x,n,net.flow.d,42,True,1.,probe=True)
            for arm in ("warm","risk","gain"):
                stage=Stage(arm,None if arm=="warm" else Path("."))
                stage.net=net
                net.stage=stage
                net.zero_grad()
                v,b,s=execute(net,q,None,None,True,False)
                self.assertEqual((int(v[-1]),int(v[8])),(11,2))
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
                self.assertGreater(net.policy.net[0].weight.grad.abs().max(),0)
                if arm=="warm":
                    self.assertEqual(int((s.mask!=q.exploration[-1,:,:112].topk(14).indices.new_zeros(2,112).scatter_(1,q.exploration[-1,:,:112].topk(14).indices,1).bool()).sum()),0)
                else:
                    self.assertTrue(torch.equal(stage.decide(b,q.exploration[1])[0],net.policy.choose(b)[0]))
            v,_,_=execute(net,sample(x,n,net.flow.d,42,False),None,None,False,False)
            self.assertEqual(v[:,-2:].tolist(),[[8,7],[3,2]])
            self.assertTrue((v[:,stage.val.index("min_gap")]>=v[:,-1]).all())

    @torch.no_grad()
    def test_replay(self):
        net=Engine("fresh")
        x=torch.rand(10,2,112,112)
        q=sample(x,torch.tensor([8,8]),1,42,True,1.,probe=True)
        _,b,s=execute(net,sample(x[:5],q.remaining,1,42,False),None,None,False,False)
        m=net.policy.choose(b)[0]
        ids,arms=alternatives(m,q.exploration[2,:,:112])
        self.assertTrue(torch.equal(arms[:,1],m))
        self.assertEqual(arms.sum(2).tolist(),[[13,14,14,14,14]]*2)
        parts=benefits(net,q,3,b,s,arms,ids)
        err=[]
        for mask in arms.unbind(1):
            _,state,lag,_,_=net.receive(masked(x[4],mask),mask,b,s,q.noise[3,:,:4],q.picks[3,:,:4],True)
            err.append(((state.image-x[4]).square()+(lag-x[3]).square()).mean(1).sum(1))
        torch.testing.assert_close(sum(parts),err[0][:,None]-torch.stack(err[1:],1),atol=2e-5,rtol=1e-4)

    def test_lock(self):
        curve=[dict(epoch=i+1,selection=j) for i,j in enumerate([30,31,32,28,29,27])]
        stage=Stage("gain",Path("."))
        self.assertEqual(stage.choose(curve)[0]["epoch"],5)
        self.assertFalse(stage.choose(curve)[2])
