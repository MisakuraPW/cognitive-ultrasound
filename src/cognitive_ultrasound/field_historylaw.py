"""Analytic attribution of sparse-update energy for *independent* warm reads.

Holding the patient's entire movie fixed, average over every possible past and
current random mask. Keep deterministic initial interpolation and observed
columns exact. Learned actions are endogenous and excluded from this model.
"""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .field_mechanism import LINES, W, lock, write_rows, write_json, seed_of
from .field_controls import image, trace
from .field_spectrum import cross_energy, r90
from .field_masklaw import PHASES, compress, grams, restricted_second_moment, correction


def trans(a):
    return a.swapaxes(-1,-2)


def diag(a):
    return np.diagonal(a,axis1=-2,axis2=-1)


def history(delta,first,b):
    """Per-frame mean and exact sums of the between-history covariances of e_t.

    delta[:,0] is x_2 - x_1, and first is x_2 - interpolation(x_1).
    Return a callable giving covariance sums over prefixes of the warm frames.
    """
    h,n,w=delta.shape
    if not (0<b<w and n>=1 and first.shape==(h,w)):
        raise ValueError("invalid history")
    r=1-b/w
    s=r*(w-b-1)/(w-1)
    m=np.empty_like(delta,dtype=np.float64)
    m[:,0]=first
    for i in range(1,n):
        m[:,i]=delta[:,i]+r*m[:,i-1]
    def prefix(count):
        if not 0<=count<=n:raise ValueError("prefix")
        l=m[:,:count]
        d=np.arange(count-1,-1,-1)
        a=(s-r*r)*(1-s**d)/(1-s)
        v=trans(l)@(l*a[None,:,None])
        idx=np.arange(w)
        v[...,idx,idx]=(r-r*r)*((l*l)*((1-r**d)/(1-r))[None,:,None]).sum(1)
        return (v+trans(v))*.5
    return m,prefix


def prob(w,b,i,j):
    """i specified indices included, j different ones excluded, without replacement."""
    if i>b or j>w-b:return 0.
    ans=1.
    for a in range(i):ans*=(b-a)/(w-a)
    for a in range(j):ans*=(w-b-a)/(w-i-a)
    return ans


def propagated(c,b,k):
    """Return E[L] and E[L C L'] for L=M+(I-M)KM over current masks.

    The last term depends on up to four distinct indices. No independence
    approximation is made for two different coordinates of the same mask.
    K need not be symmetric. Diagonal entries of K have no effect.
    """
    w=c.shape[-1]
    if c.shape[-2]!=w or k.shape!=(w,w) or not 0<b<w:raise ValueError("inputs")
    k=k*(1-np.eye(w))
    p=b/w
    p11,p20,p21,p12,p22=[prob(w,b,i,j) for i,j in ((1,1),(2,0),(2,1),(1,2),(2,2))]
    kc=k@c
    g=kc@k.T
    f=k*diag(c)[...,None,:]
    h=f@k.T
    z=k*diag(kc)[...,None,:]
    u=(p20*c+p21*(kc+trans(kc))+(p11-p21)*(f+trans(f))
       +p22*(g-z-trans(z)+k*k.T*c)+(p12-p22)*h)
    idx=np.arange(w)
    u[...,idx,idx]=p*diag(c)+p21*diag(g)+(p11-p21)*diag(h)
    return p*np.eye(w)+p11*k,(u+trans(u))*.5


def split(a,v,j,t):
    """Mean over actions, residual between pasts, residual of the final read."""
    x=j@a@j.T
    y=j@v@j.T
    return np.stack([x,y,t-x-y,t],axis=0)


def components(a,v,b,k):
    c=a+v
    w=c.shape[-1]
    p=b/w
    j,t=propagated(c,b,k)
    measured=restricted_second_moment(c,b)
    variants=np.stack([split(a,v,np.eye(w),c),
                       split(a,v,p*np.eye(w),measured),
                       split(a,v,j,t)])
    mse=np.stack([diag(c).mean((-1,-2)),
                  diag(c-2*j@c+t).mean((-1,-2))/(1-p)])
    return variants,mse


NAMES=("before","observed","corrected")
PARTS=("mean","past","now","total")


def patient(x,k,seed):
    error,mask,_,_,initial=trace(x,seed)
    if len(x)<33:raise ValueError("short video")
    # The same realized history as masklaw is retained only for cross-checks.
    realized=compress(error)
    obs=realized*mask[None]
    fixed=correction(realized,mask[None],k)
    reference=np.array([(y*y).mean() for y in (realized,obs,fixed)])
    z=compress(x)
    d=np.diff(z,axis=1)
    m,prefix=history(d,z[:,1]-compress(initial[None])[:,0],LINES)
    ends=(0,7,31,len(x)-1)
    pv=[prefix(i) for i in ends]
    fields=[]; performance=[]
    for i,j in ((0,1),(1,2),(2,3),(0,3)):
        a=grams(m[:,ends[i]:ends[j]])
        v=(pv[j]-pv[i])/(ends[j]-ends[i])
        parts,mse=components(a,v,LINES,k)
        fields.append(parts);performance.append(mse)
    return np.stack(fields),np.stack(performance),reference


def group(task):
    src,items,k=task
    acc=None;energy=[];mse=[];sample=[];frames=0
    for index,name in items:
        x=image(src,"val",name)
        fields,perf,emp=patient(x,k,seed_of(name))
        if acc is None:acc=np.zeros((2,*fields[-1].shape))
        acc[index%2]+=fields[-1]
        energy.append(diag(fields).mean((-2,-1)))
        mse.append(perf)
        sample.append(emp)
        frames+=len(x)
    return acc,energy,mse,sample,frames


def intervals(e,p):
    rng=np.random.default_rng(1161)
    n=len(e)
    sel=rng.integers(0,n,(4000,n))
    def ratio(num,den):
        y=num[sel].mean(1)/den[sel].mean(1)
        return [float(num.mean()/den.mean()),*map(float,np.quantile(y,[.025,.975]))]
    out=[]
    for f,phase in enumerate(PHASES):
        for i,name in enumerate(NAMES):
            a=e[:,f,i]
            ref=p[:,f,0]
            item=dict(phase=phase,source=name,power=float(a[:,3].mean()),
                      parts={t:ratio(a[:,j],a[:,3]) for j,t in enumerate(PARTS[:3])},
                      mse_before=float(ref.mean()),mse_after=float(p[:,f,1].mean()),
                      relative_drop=ratio(ref-p[:,f,1],ref))
            out.append(item)
    return out


def spectra(u,axes):
    q=np.eye(W)-axes@trans(axes)
    out=[]
    for space,c in [("raw",u),("orthogonal",q@u@q)]:
        a,b=c
        power=cross_energy(a,b)+cross_energy(b,a)
        for i,s in enumerate(NAMES):
            t=power[i,3].sum()
            np.testing.assert_allclose(power[i,:3].sum(),t,rtol=1.e-9)
            for j,part in enumerate(PARTS):
                y=power[i,j]
                if y.sum()<t*1.e-12:continue
                out.append(dict(space=space,source=s,part=part,
                                fraction=float(y.sum()/t),r90=r90(y),
                                first8=float(y[:8].sum()/y.sum())))
    return out


def main(out,data,nproc):
    names,reference,digest=lock()
    def single(tag):
        ready=list(out.parent.glob(tag+"-*/complete.json"))
        if len(ready)!=1 or json.loads(ready[0].read_text())["split"]!=digest:
            raise ValueError("expected one verified reference "+tag)
        return ready[0].parent
    base=single("masklaw")
    ref=json.loads((base/"result.json").read_text())
    path=single("spectrum")/"basis.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=ref["basis"]:raise ValueError("basis")
    with np.load(path,allow_pickle=False) as z:
        axes=z["axes"]
    k=sum(v*np.eye(W,k=int(i)) for i,v in ref["kernel"].items())
    val=list(enumerate(names["val"]))
    tasks=[(data,val[i:i+25],k) for i in range(0,len(val),25)]
    u=None;e=[];p=[];r=[];frames=0
    with ProcessPoolExecutor(nproc) as pool:
        for acc,energy,mse,sample,t in pool.map(group,tasks):
            if u is None:u=np.zeros_like(acc)
            u+=acc;e.extend(energy);p.extend(mse);r.extend(sample);frames+=t
            print("INTEGRATED",frames,flush=True)
    e=np.asarray(e);p=np.asarray(p);u/=len(e)
    if frames!=reference["val"]["frames"] or len(e)!=500:raise ValueError("coverage")
    np.testing.assert_allclose(e[...,:3].sum(-1),e[...,3],rtol=1.e-8,atol=1.e-12)
    if e.min()<-1.e-12 or np.linalg.eigvalsh(u).min()<-1.e-10:
        raise ArithmeticError("energy or PSD check")
    empirical=np.mean(r,0)
    comparison={a["source"]:a["power"] for a in ref["rows"]
                if a["space"]=="raw" and a["phase"]=="warm"}
    np.testing.assert_allclose(empirical,[comparison[s] for s in NAMES],rtol=1.e-9,atol=1.e-12)
    np.testing.assert_allclose(e[:,:,1,3],(LINES/W)*e[:,:,0,3],rtol=1.e-10)
    rows=spectra(u,axes)
    stats=intervals(e,p)
    data=dict(cases=len(val),frames=frames,split=digest,reference=base.name,
              basis=ref["basis"],kernel=ref["kernel"],rows=rows,stats=stats,
              sampled=dict(zip(NAMES,empirical.tolist())),bootstrap=4000)
    write_rows(out/"spectra.csv",rows)
    np.savez(out/"groups.npz",case_power=e,case_mse=p,raw=u)
    write_json(out/"result.json",data)
    write_json(out/"complete.json",dict(split=digest,frames=frames,cases=len(val),
               result_sha=hashlib.sha256((out/"result.json").read_bytes()).hexdigest()))
    print("HISTORY_LAW",[(s["source"],[round(y[0],4) for y in s["parts"].values()])
                         for s in stats if s["phase"]=="warm"],flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
