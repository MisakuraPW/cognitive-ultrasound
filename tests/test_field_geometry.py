"""Geometry is a property of the acquisition, not of the FM or the readout."""
import unittest
import torch
from cognitive_ultrasound.field_model import Engine,FieldSpec
from cognitive_ultrasound.field_test import Online
from cognitive_ultrasound.field_steps import sample,execute,observation_risk
from cognitive_ultrasound.rb_model import ld


class FieldGeometry(unittest.TestCase):
    def test_spec(self):
        a=FieldSpec()
        self.assertEqual(a.first().nonzero()[:,1].tolist(),list(range(0,112,8)))
        for bad in (dict(height=34),dict(particles=1),dict(lines=112),
                    dict(lines=2,initial=(3,3)),dict(lines=1,initial=(-1,)),
                    dict(lines=1,initial=(112,)),dict(lines=8,initial=(4,))):
            with self.assertRaises(ValueError):
                FieldSpec(**bad)

    def test_system(self):
        torch.set_num_threads(1)
        for variant,k in (("detail",2),("carry",3),("direct",8),("through",5)):
            torch.manual_seed(12)
            shape=FieldSpec(48,37,5,k,(0,4,18,22,36))
            net=Engine(variant,shape)
            x=torch.randn(5,2,48,37).clamp(-1,1)
            n=torch.tensor([3,3])
            q=sample(x,n,net.flow.d,9,True,particles=k)
            h,b,s=execute(net,q,None,None,True,False)
            self.assertTrue(h.isfinite().all())
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
            self.assertEqual(b.post.shape,(2,k,net.flow.d,24,37))
            with torch.no_grad():
                api=Online(net,"cpu")
                api.reset("first",True)
                previous=None
                for t,frame in enumerate(x[:,0]):
                    ix=api.plan()
                    if not t:
                        self.assertEqual(ix.tolist(),list(shape.initial))
                    self.assertEqual(len(ix.unique()),5)
                    view,late=api.receive(ix,frame[:,ix].T)
                    self.assertTrue(torch.equal(view[:,ix],frame[:,ix]))
                    if t>=2:
                        self.assertTrue(torch.equal(late[:,previous],x[t-1,0,:,previous]))
                    previous=ix
                now,b,s=execute(net,sample(x,n,net.flow.d,9,False,particles=k),
                                None,None,False,False)
                self.assertTrue(now.isfinite().all())
                miss=(~s.mask)[:,None].expand(-1,shape.bins,-1)
                y=ld(x[-2])
                z=b.post[:,:,0]
                target=z.mean(1)
                ref=((target-y[:,0])**2)[miss].mean()
                ctx=(b.post.mean(1),b.post.mean(1),b.post.mean(1)[:,None],None)
                res=observation_risk(b,ctx,y,s.mask,shape.lines)
                torch.testing.assert_close(res[3].mean(),ref)
                err=(z-y[:,None,0]).abs().mean(1)
                diff=(z[:,:,None]-z[:,None]).abs().sum((1,2))/(2*k*(k-1))
                torch.testing.assert_close((err-diff)[miss].mean(),res[5].mean())
