"""No private data. A tiny complex multi-coil cine exercises both planning clocks."""
from dataclasses import replace
import unittest
import torch
from .cine import plan,branch,evaluate,at
from mri31.transport import Schedule,System,receive
from mri31.run import norm


class Cine(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(523)
        self.schedule=Schedule(48,4,3)
        self.g=torch.tensor([[.7,.6,.7,.994]])
        raw=torch.randn(5,1,3,14,48,dtype=torch.complex64)
        _,self.y,self.truth=norm(raw,self.schedule)
        self.y=self.y[:,0]
        self.truth=self.truth[:,0]

    @torch.inference_mode()
    def test_visibility(self):
        for budget in (False,True):
            system=System(width=8,policy=12,reader=8,cascades=1,cg=1,budgeted=budget).eval()
            p,u=system.cold(self.y,self.schedule,65,self.g)
            changed=self.y+200*torch.randn_like(self.y)*(~p.tape.mask[:,None,None])
            p2,u2=system.cold(changed,self.schedule,65,self.g)
            actions,native,g=plan(system,p,u,self.g,self.schedule,('E1','E4','H32'))
            others,_,_=plan(system,p2,u2,self.g,self.schedule,('E1','E4','H32'))
            for key,(a,stats) in actions.items():
                torch.testing.assert_close(a.delta,others[key][0].delta)
                torch.testing.assert_close(a.scores,others[key][0].scores)
                self.assertFalse((a.delta&p.tape.mask).any())
            self.assertLess(g['identity_max'],1.e-5)
            z,ui=system.step(self.y,p,self.g,3,65,schedule=self.schedule)
            torch.testing.assert_close(ui.source,p.belief.particles)
            torch.testing.assert_close(at(system,ui,'E2').particles,z.belief.particles)
            vals,err,m=branch(system,p,actions[native][0],self.g,self.schedule,65,self.y,self.truth)
            end=list(system.acquire(self.y,self.g,self.schedule,65))[-1]
            torch.testing.assert_close(m,end.tape.mask)
            self.assertTrue((err[m]==0).all())

    @torch.inference_mode()
    def test_complete_branch(self):
        net=System(width=8,policy=12,reader=8,cascades=1,cg=1,budgeted=True).eval()
        z=evaluate(net,self.y,self.truth,self.g,self.schedule,65,('E1','E2','E4','H32'))
        self.assertEqual(len(z),3*7)
        for r in z:
            if r["arm"]==r["deployed"]:
                self.assertEqual(r["d_psnr"],0.)
                self.assertEqual(r["d_common_nmse"],0.)
            self.assertTrue(r["common"]>0)
