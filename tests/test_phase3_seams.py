"""Patch moves left posterior and the correct six input keys. No propagation past seam."""
import numpy as np
from types import SimpleNamespace
from cognitive_ultrasound.phase3_seams import patch_kernel,regions,readouts,score,T
from cognitive_ultrasound.phase3_blocks import inputs


def test_paired_prefixes():
    class Indexed:
        def __init__(self,x):
            self.x=x
        def __getitem__(self,idx):
            self.idx=idx
            return self
        def set(self,new):
            q=np.asarray(self.x).copy()
            q[self.idx]=new
            return q
    class Window(np.ndarray):
        @property
        def at(self):
            return Indexed(self)
    def scan(fn,h,args):
        out=[]
        for v in zip(*args,strict=True):
            h,y=fn(h,v)
            out.append(y)
        return h,np.stack(out)
    jax=SimpleNamespace(jit=lambda f:f,lax=SimpleNamespace(scan=scan),
                        vmap=lambda fn:lambda *v:np.stack([fn(*u) for u in zip(*v,strict=True)]))
    patch=patch_kernel(SimpleNamespace(jax=jax,kernel=lambda h,k:(h+k,)))
    old=np.arange(1,33).reshape(4,8).view(Window)
    new=patch(old,np.arange(1,33))
    np.testing.assert_array_equal(new[0],old[0])
    np.testing.assert_array_equal(new[1:,:2],[[17,27],[33,51],[49,75]])
    np.testing.assert_array_equal(new[:,2:],old[:,2:])


def test_readout():
    w=np.zeros((T,112,112,3),dtype="f")
    w[...,2]=np.arange(1,T+1)[:,None,None]
    w[...,1]=np.arange(T)[:,None,None]+4
    m=np.zeros((T+1,112),bool)
    for i in range(T+1):
        m[i,i%8::8]=True
    x=np.full((T+1,112,112,1),.5,dtype="f")
    y=x*m[:,None,:,None]
    views=readouts(w,y)
    for img,d in zip(views,[0,4,2,3],strict=True):
        for t in [8,9,10,11,16,24,31]:
            assert (img[t-1,:,m[t],0]==.5).all()
            assert (img[t-1,:,~m[t],0]==t+d).all()
    stats,full=score(views,x,m)
    assert stats.shape==(4,7,6) and full.shape==(6,)
    assert np.isfinite(stats).all()


def test_temporal_boundaries():
    all_,entry,restart,inside,head,before,mixed=regions()
    assert all_.sum()==31
    np.testing.assert_array_equal(1+np.flatnonzero(before),[8,16,24])
    np.testing.assert_array_equal(1+np.flatnonzero(mixed),[10,18,26])
    np.testing.assert_array_equal(1+np.flatnonzero(restart),[11,12,19,20,27,28])
    assert (entry.astype(int)+restart+inside+head==1).all()
