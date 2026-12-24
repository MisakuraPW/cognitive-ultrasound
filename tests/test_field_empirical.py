import unittest

import torch
from cognitive_ultrasound.field_model import Engine,VARIANTS
from cognitive_ultrasound.field_response import member_diagnostics


class FiniteCloud(unittest.TestCase):
    def test_registration_and_derivative(self):
        self.assertNotIn("empirical",VARIANTS)
        net=Engine("empirical")
        z=torch.tensor([-.7,-.2,.1,.6]).view(1,4,1,1,1).requires_grad_()
        y=torch.zeros_like(z[:,0])
        fair=net.flow.score(z,y)
        observed=net.flow.score(z,y,True)
        a=torch.autograd.grad(fair.sum(),z)[0].flatten()
        b=torch.autograd.grad(observed.sum(),z)[0].flatten()
        torch.testing.assert_close(a[[0,3]],torch.zeros(2))
        torch.testing.assert_close(b[[0,3]],torch.tensor([-1/16,1/16]))
        # Three exact values and one outlier at distance D give 0 vs D/16.
        z=torch.tensor([0.,0.,0.,.84]).reshape_as(z)
        self.assertAlmostEqual(net.flow.score(z,y).item(),0.,places=6)
        self.assertAlmostEqual(net.flow.score(z,y,True).item(),.84/16,places=6)

    def test_scores_and_heldout_region(self):
        x=torch.randn(3,4,6,10)
        y=torch.randn(3,6,10)
        mask=torch.zeros(3,10,dtype=torch.bool)
        mask[:,1::2]=True
        t=member_diagnostics(x,y,mask)
        sub=x[:,:,:,::2]
        pairs=(sub[:,None]-sub[:,:,None]).abs().mean((1,2,3,4))*.5
        err=(sub-y[:,None,:,::2]).abs().mean((1,2,3))
        torch.testing.assert_close(t["empirical_crps"],err-pairs)
        torch.testing.assert_close(t["fair_crps"],err-pairs*4/3)
        torch.testing.assert_close(t["gap_exact"],pairs/3)
        for k,v in member_diagnostics(x[:,[1,0,3,2]],y,mask).items():
            torch.testing.assert_close(t[k],v)

    def test_exactly_one_training_difference(self):
        f=Engine("direct").flow
        g=Engine("empirical").flow
        g.load_state_dict(f.state_dict(),strict=True)
        n,d,h,w=1,1,56,112
        old=None
        mask=torch.zeros((n,w),dtype=torch.bool)
        mask[:,::8]=True
        for warm in (False,True):
            p=(torch.randn(n,112,112),mask,old,torch.randn(n,5,2,d,h,w),
               torch.randint(4,(n,5)),torch.randn(n,2,d,h,w),torch.rand(n),torch.ones(n))
            left,l=f(*p)
            right,r=g(*p)
            for a,b in zip((*left,*l),(*right,*r),strict=True):
                self.assertTrue(torch.equal(a,b))
            def scores(flow,state,ctx):
                return flow.losses(state,ctx,mask,p[5],p[-1],warm=warm)
            delta=scores(g,right,r)-scores(f,left,l)
            self.assertTrue(torch.equal(delta[:,[0,1,3]],torch.zeros(n,3)))
            if warm:self.assertTrue((delta[:,2]>0).all())
            else:self.assertTrue((delta[:,2]==0).all())
            old=left.truncated()
