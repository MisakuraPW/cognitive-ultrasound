"""Synthetic, local-only numerical and isolation checks."""
import tempfile
import os
import numpy as np
from pathlib import Path
import common as C
import e2,e6

def test():
    rng=np.random.default_rng(42)
    v=np.array([-3.,1.,2.,8.])
    w=np.array([1.,2.,3.,5.])
    a=e2.Law(v,w)
    assert np.isclose(e2.delta(a,e2.Law(v+2,w))['location'],4)
    assert e2.delta(a,e2.Law(v*2,w))['shape']<1.e-20
    b=e2.Law(np.array([0.,3.]),np.array([4.,7.]))
    assert np.isclose(e2.delta(a,b)['w2'],np.mean((np.repeat(v,w.astype(int))-np.repeat([0.,3.],[4,7]))**2))
    assert e2.delta(a,b)['shape']>0
    assert e2.delta(a,e2.Law(np.ones(4),w))['standardized'] is None
    np.testing.assert_allclose(e6.risk(v,v),e2.Law(v,np.ones(4)).crps(v))
    for s,(t,r,_) in enumerate(C.SITES):
        x=rng.normal(size=(7,112,112)).astype('f')
        x1=C.extract(x)
        x[:,:,t:t+3]=123
        x2=C.extract(x)
        np.testing.assert_equal(x1[:,s,:2],x2[:,s,:2])
        assert np.any(x1[:,s,2]!=x2[:,s,2])
        assert min(abs(np.r_[C.public(t,r),r]-t))>=abs(t-r)
        x[4:]=9
        for a0 in (x1,x2):
            z=C.rows((a0,np.array([7])),s)[0]
            np.testing.assert_equal(z[:3,:2],C.rows((C.extract(x),np.array([7])),s)[0][:3,:2])
    with tempfile.TemporaryDirectory() as t:
        os.environ['LAW_SHA']='test'
        path=Path(t)
        os.environ["LAW_ROOT"]=str(path)
        C.ROOT=e2.ROOT=e6.ROOT=path
        C.CACHE=path/'cache'
        C.CACHE.mkdir()
        for split,n in [('train',300),('val',32),('test',28)]:
            size=rng.integers(4,28,n)
            a=rng.normal(size=(size.sum(),len(C.SITES),7)).astype('f')
            a[:,:,2]+=a[:,:,0]*.6
            C.publish(C.CACHE/(split+'.npy'),a)
            C.publish(C.CACHE/(split+'_n.npy'),size)
            for label in C.LABELS:
                z,i,w,old,y=C.rows((a,size),1,label)
                np.testing.assert_allclose(np.bincount(i,w),1)
                assert len(y)==size.sum()-n*(2+(label=='next'))
                start=size[0]
                if label=='next':assert y[i==1][0]==a[start+3,1,2]
                if label=='change':assert y[i==1][0]==a[start+2,1,2]-a[start+1,1,2]
        m=dict(cuts=[C.cuts(C.rows(C.load('train'),s)[0]).tolist() for s in range(len(C.SITES))])
        for label in C.LABELS:
            result=e2.describe(C.load('train'),C.load('val'),0,label,True,m['cuts'][0],'val',path)
            assert result['videos']==32
        for plus in [False,True]:
            p=path/str(plus)
            p.mkdir()
            (p/'val').mkdir()
            e6.fit(plus,m,p)
            for s,c in enumerate(m['cuts']):
                e6.evaluate((s,plus,c,'val',p))
            e6.summarize(p,'val')
            with np.load(p/'val/video.npz') as f:
                assert len(f.files)==58 and all(np.isfinite(a).all() for a in f.values())
    print('THEORY26_CHECK_OK')

if __name__=='__main__':test()
