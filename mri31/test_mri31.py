import unittest
from pathlib import Path
import numpy as np
import torch
from .physics import (Budget,reveal,rss,encode,adj,encoding_overlap,consistent,gram_lines,project_particles,
                      assimilate,scale_from_center)
from .run import Model,training_step,norm,rollout,encode_mask,decode_mask,metrics,PROTOCOLS
from .model import MODES
from .pack import hybrid,split_mr,public_files

class Full(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(811)
        self.x=torch.randn(5,1,4,16,41,dtype=torch.complex64)
        self.g=torch.ones(1,4)
        self.b=Budget(41,4,'total')
        self.c,self.y,self.target=norm(self.x,self.b)

    def test_conversion(self):
        files=[r for r in public_files() if r['dir']=='OCMR/fs']
        self.assertEqual(len(split_mr(files)),165)
        for w,n,x,c in [(416,328,416,120),(512,404,256,148),(320,320,160,0)]:
            z=np.ones((3,6,n),np.complex64)
            t=hybrid(z,w,x,c,False)
            self.assertEqual(t.shape,(3,6,x))
            self.assertLess(abs(t[1,3,x//2]-n/np.sqrt(w)),1e-4)

    def test_protocols(self):
        for w in range(104,209):
            for mode,r in PROTOCOLS:
                a=Budget(w,r,mode)
                self.assertEqual(a.center(1,'cpu').sum(),a.acs)
                self.assertTrue(a.acs<a.k<w)
        self.assertEqual(Budget(144,4,'total').k,36)
        self.assertEqual(Budget(144,4,'outer').k,45)

    def test_physics(self):
        a=self.y[0];s=self.y[1];p=self.y[2]
        self.assertTrue(torch.allclose((a.conj()*encode(p[:,0],s)).sum(),
                                      (adj(a,s).conj()*p[:,0]).sum(),rtol=2e-5,atol=1e-5))
        k=consistent(p[:,0],a,self.c,s)
        self.assertTrue(torch.equal(reveal(k,self.c),reveal(a,self.c)))
        self.assertTrue(torch.allclose(encoding_overlap(s),encoding_overlap(s[:,[1,2,0,3]]),atol=1e-5))
        yp=project_particles(p,s)
        idx=torch.tensor([3,1,2,0])
        self.assertTrue(torch.allclose(assimilate(p,yp,a,self.c),assimilate(p[:,idx],yp[:,idx],a,self.c),
                                       atol=2e-5,rtol=1e-5))
        self.assertTrue(torch.allclose(gram_lines(yp[:,:, [2,3,0,1]]),gram_lines(yp),atol=1e-4))
        self.assertTrue(torch.equal(scale_from_center(a,self.c),scale_from_center(reveal(a,self.c),self.c)))

    def test_clock(self):
        for m in ('past','joint'):
            net=Model(m,width=8,steps=1).eval()
            def call(y,lag=False):
                return rollout(net,y,self.g,self.c,self.b,317,lag)
            x,_,mask,_=call(self.y)
            self.assertTrue(torch.equal(mask,decode_mask(encode_mask(mask),self.b,'cpu')))
            y=self.y.clone()
            y[2:]=y[2:]+17.
            x2,_,m2,_=call(y)
            self.assertTrue(torch.equal(x[:2],x2[:2]))
            self.assertTrue(torch.equal(mask[:3 if m=='past' else 2],m2[:3 if m=='past' else 2]))
            z,_,m3,_=call(torch.where(mask[:,:,None,None,:],self.y,0.),True)
            self.assertTrue(torch.equal(m3,mask))
            self.assertTrue(torch.equal(x,z))

    def test_all_train(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                net=Model(mode,width=8,steps=1)
                opt=torch.optim.AdamW(net.parameters())
                v,n=training_step(net,opt,self.x,self.g,7,0,4,31,self.b)
                self.assertTrue(torch.isfinite(v).all() and n==33)
                if net.use:self.assertGreater(v[-1].item(),0.)
                z,_,m,q=rollout(net,self.y,self.g,self.c,self.b,810,True)
                self.assertEqual(q['measured_max'],0.)
                self.assertTrue(np.isfinite(metrics(z[:,0],self.target[:,0],self.target.max())['ssim']))

if __name__=='__main__':unittest.main()
