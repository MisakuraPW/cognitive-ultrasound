import unittest
import torch
import numpy as np
from .sense import fwd,inv,solve,solve_series,cg,complete,maps,GRID

class TestSense(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(811);torch.set_num_threads(1)
        self.y=torch.randn(4,5,16,33,dtype=torch.complex64)
        self.m=torch.rand(4,33)>.72
        self.m[:,11:21]=True
    def test_identity_and_acs(self):
        y,m=self.y,self.m
        s=maps(y)
        torch.testing.assert_close(s,maps(torch.where(m[:,None,None,:],y,0.)))
        self.assertTrue(torch.allclose(fwd(inv(y)),y,atol=1e-6))
        v=complete(y,m,s,cg(y,m,s,.003))
        self.assertTrue(torch.equal((v-y)*m[:,None,None,:],torch.zeros_like(y)))
        for method in GRID:
            truth=inv(y).abs().square().sum(1).sqrt()
            torch.testing.assert_close(solve(y,torch.ones_like(m),method),truth)
            a=solve_series(y,m,method)
            q=torch.where(m[:,None,None,:],y,33*y)
            torch.testing.assert_close(solve_series(q,m,method),a)
            q[-1]+=27.
            torch.testing.assert_close(solve_series(q,m,method)[:-1],a[:-1])
            self.assertTrue(torch.isfinite(a).all())
    def test_dense(self):
        y,m=self.y[0:1,:,:3,:],self.m[:1]
        s=maps(y)
        n=y.shape[-1]
        a=torch.fft.fftshift(torch.fft.fft(torch.fft.ifftshift(torch.eye(n),dim=0),dim=0,norm='ortho'),dim=0)
        q=torch.randn(1,3,n)
        x=cg(y,m,s,.003,q,.16,steps=48)
        for i in range(3):
            M=(a[m[0]][None]*s[0,:,i,None,:]).flatten(0,1)
            r=y[0,:,i,m[0]].flatten()
            t=torch.linalg.solve(M.H@M+.163*torch.eye(n),M.H@r+.16*q[0,i])
            torch.testing.assert_close(x[0,i],t,atol=2e-5,rtol=2e-5)
    def test_sigpy(self):
        try:
            import sigpy as sp
            from sigpy.mri.app import SenseRecon
        except ImportError:
            self.skipTest('optional independent SigPy check')
        y,m=self.y,self.m
        s=maps(y)
        for lam in (.003,.025):
            x=cg(y,m,s,lam,steps=96)[0].numpy()
            k=sp.fft(y[0].numpy(),axes=(1,))*m[0].numpy()
            ref=SenseRecon(k,s[0].numpy(),lamda=lam,weights=m[0].float().numpy()[None],
                           max_iter=96,show_pbar=False,tol=1.e-6).run()
            err=np.linalg.norm(x-ref)/np.linalg.norm(ref)
            print('SigPy relative norm',lam,err,flush=True)
            self.assertLess(err,1e-4)
