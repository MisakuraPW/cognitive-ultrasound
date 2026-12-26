import unittest
import torch
from .adapter import Transfer,selected,acs
from .training import run_sequence,train_batch,ssim,partition

class Trial(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(3);torch.manual_seed(34)
    def test_splits(self):
        z=partition([dict(group=i) for i in 'abcdef'],'c')
        self.assertEqual(z['test'][0]['group'],'c')
        self.assertEqual(len(z['train']),4)
    def test_closure(self):
        for mr in (False,True):
            n=Transfer(mr)
            w=121 if mr else 140;n.configure(w)
            x=torch.rand(5,1,6,n.height,w,dtype=torch.complex64 if mr else torch.float32)*.1
            y=torch.rand(5,1,n.height,w)
            opt=torch.optim.AdamW(n.parameters(),lr=.0003)
            for epoch in (1,4):
                z,k=train_batch(n,opt,x,y,torch.tensor([5]),epoch,24,0,1,1,False,3)
                self.assertTrue(torch.isfinite(z).all() and z[-1]==5)
            # Save and strict restore independently of current ky width.
            other=Transfer(mr); other.load_state_dict(n.state_dict())
            a,b,ref,m,_=run_sequence(n,x,100)
            self.assertTrue(torch.allclose(ssim(a[:,0],a[:,0]),torch.ones(5),atol=1e-4))
            q=x.clone()
            q[2]=selected(x[2],m[2])+selected(x[2]*11,~m[2])
            v,l,r,mask,_=run_sequence(other,q,100)
            self.assertTrue(torch.equal(a,v) and torch.equal(l,b) and torch.equal(m,mask))
            q[2:]=0
            v,l,r,mask,_=run_sequence(other,q,100)
            self.assertTrue(torch.equal(v[:2],a[:2]) and torch.equal(mask[:3],m[:3]))
            self.assertTrue(torch.equal(a[0],b[0]) and torch.equal(a[-1],b[-1]))
            self.assertTrue((mask.sum(-1)==n.spec.lines).all())
            if mr:
                self.assertTrue(mask[...,acs(w//2)].all())
                _,u=n.candidates(mask[1],torch.rand(1,w))
                self.assertTrue(u[...,acs(w//2)].all())

if __name__=='__main__':unittest.main()
