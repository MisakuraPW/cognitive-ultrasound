import unittest
import tempfile
from pathlib import Path

import torch
import numpy as np

from .analytic import LAM,gains,scale
from .echo import at_batch,savepart,summary,rand,Engine,masked,Fits,top
from .flow import EchoPath,energy_parts,solve,read_scores,candidates,delta,scrambled,outcomes
from .roll import sources,closed


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(81133)
        cls.nets={k:Engine(k).eval().requires_grad_(False) for k in ('fresh_TD','fresh','direct','carry')}
        cls.net=cls.nets["fresh_TD"]
        cls.x=torch.rand(5,2,112,112)*2-1
        cls.ns=torch.tensor([4,5])
        cls.ids=torch.tensor([0,1])
        cls.r=staticmethod(rand('cpu',2,8))

    def test_example(self):
        np.testing.assert_allclose(gains(np.diag(scale(LAM,0,2)**2)),[.85,1.125])
        np.testing.assert_allclose(scale(LAM,1,1),np.sqrt(LAM))
        self.assertEqual([int(gains(np.diag(scale(LAM,.1,n)**2)).argmax()) for n in (1,2,3)],[0,1,0])
        a=np.array([[2.,0.,1.,0.],[0.,1.,0.,0.],[1.,0.,2.,0.],[0.,0.,0.,3.]])
        np.testing.assert_allclose(gains(a),[3.5,5.5])

    def test_integrator(self):
        for k in ('E1','E2','H2','H4','R4','L8','H32'):
            visits=[]
            def v(x,s):
                visits.append(s)
                return torch.ones_like(x)
            out=solve(torch.zeros(4),v,k)
            torch.testing.assert_close(out,torch.ones_like(out))
            self.assertEqual(len(visits),int(k[1:]))
        with self.assertRaises(ValueError):
            solve(torch.zeros(4),v,"H1")
        x=torch.randn(3,4,7,5,dtype=torch.cfloat)
        v=torch.randn_like(x)
        z=energy_parts(x,v,.5,x+v*.5)
        torch.testing.assert_close(z['center']+z['inner'],z['energy'])
        torch.testing.assert_close(z['linear']+z['quadratic'],z['dvar'])

    def test_equivalence_and_causality(self):
        for key,net in self.nets.items():
            b=None
            r=rand('cpu',2,49)
            for i in range(3):
                m=net.policy.cold_mask.expand(2,-1) if b is None else net.policy.choose(b)[0]
                eps,ix=r(net.flow.d)
                y=self.x[i]
                z,_=net.flow(masked(y,m),m,b,eps,ix)
                p=EchoPath(net,torch.where(m[:,None],y,1000*torch.randn_like(y)),m,b)
                u=p.start(eps,ix)
                out=p(u,"E4" if b is None else "E2")
                for x,w in zip(z,out):
                    torch.testing.assert_close(x,w,atol=1.e-6,rtol=1.e-6)
                s,f=read_scores(net.policy,out)
                torch.testing.assert_close(s,net.policy(z))
                torch.testing.assert_close(net.policy.choose(z)[0],top(s))
                torch.testing.assert_close(net.policy(scrambled(z,torch.ones_like(z.age,dtype=torch.long))),s)
                b=z

    def test_common_pair(self):
        r=rand('cpu',2,811)
        m=self.net.policy.cold_mask.expand(2,-1)
        b,mem,*_=self.net.receive(masked(self.x[0],m),m,None,None,*r(),False)
        scores=self.net.policy(b)
        flip=torch.tensor([[True,False],[False,True]])
        sets=candidates(scores,flip)
        self.assertTrue((sets.sum(-1)==14).all())
        self.assertEqual(delta(sets).abs().sum(-1).tolist(),[[2.,6.],[2.,6.]])
        eps,ix=r()
        def test(a,x):
            return outcomes(self.net,b,mem,a,self.x[0],x,eps,ix)
        v=test(sets,self.x[1])
        w=test(candidates(scores,~flip),self.x[1])
        for k in v:
            torch.testing.assert_close(v[k],w[k].flip(-1))
        corrupted=torch.where(sets[:,0,0,None],self.x[1],self.x[1]+10)
        torch.testing.assert_close(test(sets,corrupted)['late'][:,0,0],v['late'][:,0,0])

    def test_train_isolation(self):
        f=Fits()
        z=at_batch(self.net,self.ids,self.x,self.ns,'train',0,f)
        f.add(z)
        before=f.lock('cpu')
        a=at_batch(self.net,self.ids,self.x,self.ns,'val',0,f,True)
        x=self.x.clone()
        x[2:]*=-1
        w=at_batch(self.net,self.ids,x,self.ns,'val',0,f,True)
        for k in a:
            if k.startswith('gap_'):
                torch.testing.assert_close(a[k][:2],w[k][:2])
        self.assertEqual(before,f.lock('cpu'))
        self.assertGreater((a["loss_now"][:2]-w["loss_now"][:2]).abs().max().item(),0)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            savepart(p/"part000.npz",{k:v.numpy() for k,v in a.items() if k not in ('trace','columns')})
            r=summary(p,2,[2,3])
            self.assertEqual(r["events"],5)
        q=closed(self.net,self.x,self.ns,91)
        self.assertTrue((q['E2_swaps']==0).all())
        o=sources(self.nets,self.x,self.ns,91)
        self.assertTrue(all(torch.isfinite(v).all() for v in o.values()))


if __name__=='__main__':
    unittest.main()
