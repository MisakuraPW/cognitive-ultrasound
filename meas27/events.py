"""E7/E8. Measurements from the pre-declared full split. No trained imager."""
import os
from pathlib import Path
import numpy as np
from cognitive_ultrasound.field_mechanism import write_json, write_rows, NAMES

CENTERS=(26,37,46)
DEPTHS=(16,40,64)
SPLIT='86a8590c5bce38a3681922bf0e1c8b87d0db435f297789d6b3dfa041f07bf9d7'
Q=6

def plan(p,wide):
    """At t+1, a last-line contrast or a symmetric pair of complete masks.
    The event window covers t-2,t-1,t,t+1,t+2. Indices are zero based."""
    q=111-p
    left=[p-3,p+3]; right=[111-x for x in left]
    # Fixed prior observations in all three frames. Four local anchors in every history.
    pool=[i for i in range(3,55) if abs(i-p)>=6]
    far=[pool[i] for i in np.linspace(0,len(pool)-1,5).round().astype(int)]
    history=left+right+far+[111-i for i in far]
    if wide:
        extra=[pool[i] for i in np.linspace(1,len(pool)-2,11).round().astype(int)]
        a=[p-1,p,p+1]+[i if j%2==0 else 111-i for j,i in enumerate(extra)]
        b=[111-i for i in a]; s=[]; gap=2
    else:
        s=left+right+far[:4]+[111-i for i in far[:4]]+[56]
        a=[p]; b=[q]; gap=1
    y=[p-gap,p+gap,q+gap,q-gap]
    assert len(set(history))==14 and len(set(s+a))==len(set(s+b))==14
    assert len(set(s+a+b))==len(s)+len(a)+len(b)
    assert not set(y)&set(s+a+b+history)
    assert not (set(a+b)&set(left+right))
    return dict(center=p,other=q,history=history,S=s,A=a,B=b,target=y,
                other_hidden=sorted(set(range(112))-set(s+a+b+y)))

def vmean(x,video):
    x=np.asarray(x)
    return np.bincount(video,weights=x)/np.bincount(video)

class Events:
    def __init__(self,data,lengths,band,design):
        if int(np.sum(lengths))!=len(data) or min(lengths)<5:
            raise ValueError('invalid video boundaries')
        self.lengths=np.array(lengths,dtype=np.int64)
        self.video=np.repeat(np.arange(len(lengths),dtype=np.int32),self.lengths-4)
        self.t=np.arange(len(self.video))+2+4*self.video
        self.data=data[:,band,:]
        self.plan=design
        # Equal mass per video; no frame is joined across recordings.
        self.w=(1/(self.lengths[self.video]-4)).astype(np.float64)
        self.hist=np.concatenate([self.take(j,'history',4) for j in (-2,-1,0)],1)
        self.n=len(self.t)

    def take(self,offset,key,n=None):
        cols=self.plan[key][:n]
        return self.data[(self.t+offset)[:,None],cols].astype(np.float32,copy=False)

    def blocks(self,rows=32768):
        for k in range(0,self.n,rows):yield slice(k,min(k+rows,self.n))

    @classmethod
    def read(cls,k,band,design):
        d=Path(os.environ['M27_ROOT'])/'echo'
        return cls(np.load(d/(k+'.npy'),mmap_mode='r'),np.load(d/(k+'_n.npy')),band,design)

def features(hist,fit=None):
    # New information absent from coarse features even in disguised form.
    a,b,c=[x.astype(np.float32) for x in np.split(hist,3,axis=1)]
    old=np.column_stack((a,b,b-a))
    if fit is None:
        r=c-b
        center=np.mean(r,axis=0,dtype=np.float64).astype('f')
        scale=np.maximum(np.std(r,axis=0,dtype=np.float64),.0001).astype('f')
        fit=(center,scale)
    r=(c-b-fit[0])/fit[1]
    j=np.abs(r[:,:2]).mean(1)-np.abs(r[:,2:]).mean(1)
    # A small second-order basis on physical observables, no geometry embedding.
    def base(x):
        return np.column_stack((x,np.abs(x),x*x,x[:,0]*x[:,1],x[:,2]*x[:,3]))
    xc=base(old)
    xj=np.column_stack((base(r),base(c),j,np.abs(j),r*b,r*(b-a),
                      r[:,0]*r[:,2],r[:,1]*r[:,3]))
    return xc,xj,j,fit

def interp_fit(x,y,w,reg=.002):
    # Standardized, video-weighted ridge. Accumulate moments in double precision.
    d=x.shape[1]; gram=np.zeros((d+1,d+1)); prod=np.zeros((d+1,y.shape[1]))
    for i in range(0,len(w),32768):
        s=slice(i,i+32768); m=np.ones((len(x[s]),1+d)); m[:,1:]=x[s]
        u=m.T*w[s]
        gram+=u@m; prod+=u@y[s]
    mass=gram[0,0]
    v=np.maximum(np.diag(gram)[1:]-gram[0,1:]**2/mass,mass*1e-10)
    gram[1:,1:]+=np.diag(reg*v)
    return np.linalg.solve(gram,prod)

def predict(x,coeff):
    return x@coeff[1:]+coeff[0]

def stable_boot(a,rounds=3000):
    a=np.asarray(a,dtype=np.float64)
    idx=np.random.default_rng(27017).integers(0,len(a),size=(rounds,len(a)))
    return a[idx].mean(1)

def summary(arr,names,ref,pairs):
    out={'means':dict(zip(names,arr.mean(0).tolist())),'paired':{}}
    for a,b in pairs:
        x=arr[:,names.index(a)]; y=arr[:,names.index(b)]
        est=x-y; base=stable_boot(x)
        diff=stable_boot(est)
        out['paired'][a+'-'+b]={'delta':float(est.mean()),'ci':np.quantile(diff,[.025,.975]).tolist(),
            'improved':float((est>0).mean()),'relative_pct':float(100*est.mean()/x.mean()) if x.mean()!=0 else None,
            'pct_ci':np.quantile(100*diff/np.maximum(base,1e-20),[.025,.975]).tolist()}
    return out

def by_video(metrics,v):
    return np.column_stack([vmean(a,v) for a in metrics.values()]),list(metrics)

def calibrated(edges,adv,delta,v,w):
    # Supports equal-video weighting, not pooled-frame uncertainty.
    bins=np.searchsorted(edges,adv,side='right')
    res=[]
    for j in range(len(edges)+1):
        b=bins==j
        if not np.any(b): continue
        mass=np.bincount(v,weights=b*w)
        y=np.bincount(v,weights=b*w*delta)
        ci=stable_boot(y)/np.maximum(stable_boot(mass),1e-12)
        res.append(dict(bin=j,count=int(b.sum()),video_mass=float(mass.sum()/len(mass)),
                    predicted=float((adv*w*b).sum()/mass.sum()),actual=float(y.sum()/mass.sum()),
                    ci=np.quantile(ci,[.025,.975]).tolist()))
    return res
