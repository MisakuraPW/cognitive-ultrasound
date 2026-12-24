import unittest
import torch
from cognitive_ultrasound.field_model import Engine,Field
from cognitive_ultrasound.field_steps import sample,Runner,flatten


class Interventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @torch.no_grad()
    def test_direct_is_relabeling_equivariant_and_has_no_warm_jitter(self):
        torch.manual_seed(1)
        k=4
        net=Engine("direct")
        eps=torch.randn(1,k,2,1,56,112)
        ids=torch.tensor([[2,3,1,0]])
        mask=net.policy.cold_mask
        x=torch.rand(1,112,112)
        old=net.flow(x,mask,None,eps,ids)[0]
        shifted=Field(old.post[:,[2,3,1,0]],old.forecast[:,[2,3,1,0]],old.last,old.age)
        y=torch.rand_like(x)
        target=net.flow(y,mask,old,eps,ids)[0]
        other=net.flow(y,mask,shifted,eps*0,ids)[0]
        torch.testing.assert_close(target.post[:,[2,3,1,0]],other.post,atol=2.e-6,rtol=1.e-5)
        torch.testing.assert_close(target.forecast[:,[2,3,1,0]],other.forecast,atol=2.e-6,rtol=1.e-5)
        ctr=net.flow.prepare(y,mask,old)[0]
        src=net.flow.source(eps,ids,old,mask,ctr)
        torch.testing.assert_close((src+ctr[:,None])[:,:,1],old.forecast,atol=2.e-6,rtol=1.e-5)
        more=torch.rand(1,5,2,1,56,112)
        picks=torch.cat([ids,ids[:,0:1]],dim=1)
        train=net.flow.source(more,picks,old,mask,ctr,True)
        torch.testing.assert_close(train[:,4],train[:,2])
        self.assertFalse((src[:,:,0]*mask[:,None,None,None]).any())

    def test_gradient_horizon_differs_forward_unchanged(self):
        torch.manual_seed(8)
        x=torch.rand(5,1,112,112)
        q=sample(x,torch.tensor([3]),1,246,True,.15)
        a,b=Engine("carry"),Engine("through")
        b.load_state_dict(a.state_dict())
        p=Runner(a,True,False)(q,None,None)
        v=Runner(b,True,False)(q,None,None)
        for r,s in zip(flatten(p),flatten(v),strict=True):
            torch.testing.assert_close(r,s,rtol=1.e-6,atol=1.e-6)
        for par in b.parameters():
            self.assertTrue(torch.isfinite(par.grad).all())
        self.assertGreater(float((a.flow.kernel.grad-b.flow.kernel.grad).abs().max()),1.e-6)
        self.assertFalse(any(y.requires_grad for y in v[1]+v[2]))
        for r,s in zip(a.policy.parameters(),b.policy.parameters()):
            torch.testing.assert_close(r.grad,s.grad)
        for r,s in zip(a.reader.parameters(),b.reader.parameters()):
            torch.testing.assert_close(r.grad,s.grad)

    def test_particle_probe(self):
        torch.manual_seed(1)
        net=Engine("fresh")
        x=torch.randn(1,112,112)
        n=8
        with torch.no_grad():
            b=net.flow(x,net.policy.cold_mask,None,torch.randn(1,n,2,1,56,112),torch.zeros(1,n,dtype=torch.long))[0]
            self.assertEqual(b.post.shape,(1,n,1,56,112))
            self.assertEqual(int(net.policy.choose(b)[0].sum()),14)
