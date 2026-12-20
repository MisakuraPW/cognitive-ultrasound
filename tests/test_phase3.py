import unittest
import numpy as np
from cognitive_ultrasound.phase3_readout import slots,summarize_windows
from cognitive_ultrasound.speedbench import CoarseProfile

class Readout(unittest.TestCase):
    def test_slots(self):
        w=np.arange(18).reshape(6,1,1,3).repeat(2,axis=2)
        y=np.zeros((6,1,2,1))
        y[:,0,1,0]=np.arange(6)+20
        for d,p in enumerate(slots(w,y)):
            np.testing.assert_array_equal(p[:,0,0,0],3*np.arange(6-d)+2+2*d)
            np.testing.assert_array_equal(p[:,0,1,0],y[:6-d,0,1,0])

    def test_scope(self):
        w=np.random.default_rng(42).normal(size=(7,112,112,3)).astype("f")
        x=w[...,2:]*.9
        m=np.zeros((7,112),bool)
        m[:,::8]=True
        y=x*m[:,None,:,None]
        rows=summarize_windows(w,y,x,m)
        self.assertEqual([r["targets"] for r in rows],[6,4,5,4,4,4,5,4,4,4])
        for r in rows[-4:]:
            self.assertAlmostEqual(r["mse"],r["component_mse"]-r["disagreement"],6)

    def test_interval(self):
        from cognitive_ultrasound.student_casl import replay_engine
        from unittest.mock import patch
        with patch("cognitive_ultrasound.student_casl.Adapter") as adapter:
            replay_engine("dummy",8)
            self.assertEqual(adapter.call_args.args[1],dict(initial_step=450,precision="float32",inference_steps=8,guidance_steps=8))

class Innovation(unittest.TestCase):
    def test_joint(self):
        from cognitive_ultrasound.phase3_innovation import initial
        rng=np.random.default_rng(3)
        w=rng.standard_normal((112,112,3)).astype("f")
        f=rng.standard_normal((3,56,112)).astype("f")
        for k in ("real","prev","neutral","residual"):
            v=initial(w,f,k)
            np.testing.assert_array_equal(v[...,:2],w[...,:2])
            np.testing.assert_allclose(v[::2,:,2]-v[1::2,:,2],w[::2,:,2]-w[1::2,:,2],atol=1e-6)
        delta=initial(w,f,"real")-initial(w,f,"neutral")
        np.testing.assert_allclose(delta,initial(w,f,"residual")-w,atol=1e-6)

    def test_history_and_mask(self):
        from cognitive_ultrasound.phase3_innovation import query
        from cognitive_ultrasound.recon_single import advance
        from types import SimpleNamespace
        m=np.zeros((7,112),bool)
        for i in range(7):
            m[i,i::8]=True
        y=np.arange(7,dtype="f")[:,None,None,None]*np.ones((7,112,112,1),"f")*m[:,None,:,None]
        def run(*a):
            def sample(buf,m,w,key):
                return m+buf
            return advance(sample,lambda k,n:np.arange(n),*a,np)[:1]
        eng=SimpleNamespace(kernel=run)
        cold=dict(resume_buffer=np.zeros((112,112,3),"f"),resume_mask=np.zeros((112,112,3),"f"))
        cold["resume_mask"][...,1]=m[0]
        for t in range(1,6):
            r=query(eng,None,cold,y,m,np.arange(7),t)
            z=query(eng,None,cold,y,m,np.arange(7),t,False)
            np.testing.assert_array_equal(z[...,:2],r[...,:2])
            self.assertFalse(z[...,2].any())
            for j in range(3):
                k=t-2+j
                np.testing.assert_array_equal(r[0,:,j],m[k]*(k+1))
            alt=y.copy()
            alt[t+1:]=99
            np.testing.assert_array_equal(query(eng,None,cold,alt,m,np.arange(7),t),r)

    def test_neutral(self):
        import torch
        from cognitive_ultrasound.phase3_features import residual_zero
        z=torch.randn(1,4,56,112)
        mask=torch.zeros(1,112,dtype=torch.bool)
        mask[:,::8]=True
        y=residual_zero(z,mask)
        self.assertFalse(y[:,:,1::8].any())
        torch.testing.assert_close(y[:,::2,::8],z.mean(1)[:,:,::8])

class Chunks(unittest.TestCase):
    def test_prefix_only(self):
        from cognitive_ultrasound.phase3_blocks import seeds,inputs,T
        m=np.zeros((T+1,112),bool)
        for t in range(T+1):
            m[t,t%8::8]=True
        y=np.arange(T+1,dtype="f")[:,None,None,None]*np.ones((T+1,112,112,1),"f")*m[:,None,:,None]
        c=dict(resume_buffer=np.zeros((112,112,3),"f"),resume_mask=np.zeros((112,112,3),"f"),resume_posterior_samples=np.zeros((2,112,112,3),"f"))
        c["resume_mask"][...,1]=m[0]
        h=seeds(m,y,c)
        np.testing.assert_array_equal(h[1:,0,0],[[6,7,8],[14,15,16],[22,23,24]])
        aux=y.copy()
        aux[9:]+=1
        np.testing.assert_array_equal(seeds(m,aux,c)[:2],h[:2])
        buf,h,keys,_,_=inputs(m,y,c,np.arange(T))
        for t in range(2,T+1):
            np.testing.assert_array_equal(h[t-1,0,:,:2],m[t-2:t].T)
            np.testing.assert_array_equal(buf[t-1,...,2],y[t-1,...,0])

    def test_one_left_boundary(self):
        from cognitive_ultrasound.phase3_blocks import exchange
        h=np.arange(4*8).reshape(4,8)
        result=exchange(h,np.array([-1,0,0,0]),np)
        np.testing.assert_array_equal(result,[-1,7,15,23])
