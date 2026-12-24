"""Identification of sparse online updates. No learned field or image test set.

Fits any hyper-parameter only on training data. Patient personalization is
evaluated strictly after a prefix. The complete-prefix oracle is labelled.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import os

import numpy as np

from .field_mechanism import (lock,read,write_rows,write_json,quadratic,dense,
                             risk,local,cov,adapt,seed_of,W,LINES,RANKS)


def trace(x,seed):
    n,h,w=x.shape
    rng=np.random.default_rng(seed)
    a=rng.random((n,w)).argsort(1)[:,:LINES]
    a[0]=np.arange(0,w,w//LINES)
    m=np.zeros((n,w),bool)
    m[np.arange(n)[:,None],a]=True
    grid=np.arange(w)
    initial=np.array([np.interp(grid,a[0],v[a[0]]) for v in x[0]],np.float32)
    times=np.maximum.accumulate(np.where(m,np.arange(n)[:,None]+1,0),axis=0)[:-1]
    old=np.concatenate((initial[None],x),0).transpose(0,2,1)[times,grid].transpose(0,2,1)
    stale=np.arange(2,n+1)[:,None]-times
    return x[1:]-old,m[1:],old,stale,initial


def image(root,split,name):
    x=read(root/split/name)
    return (x[:,::2]+x[:,1::2])*.5


def population(tasks):
    buf=np.zeros((7,W,W))
    total=0
    for root,name in tasks:
        x=image(root,"train",name)
        r,_,_,_,_=trace(x,seed_of(name))
        total+=len(x)
        z=r.reshape(len(r),7,8,W).transpose(1,0,2,3).reshape(7,-1,W)
        buf+=z.transpose(0,2,1)@z/z.shape[1]
    return buf,total


def train_moments(pool,data,names):
    # Only one video in the memory of each worker; return group sums.
    tasks=[(data,n) for n in names]
    work=[tasks[i:i+16] for i in range(0,len(tasks),16)]
    buf=np.zeros((7,W,W))
    n=0
    for i,(a,k) in enumerate(pool.map(population,work)):
        buf+=a
        n+=k
        if (i+1)%50==0:
            print("SHARED",i+1,len(work),n,flush=True)
    return buf/len(names),n


def estimators(pop):
    p=pop.mean(0)
    return dict(k=dense(p),reg=local(p,4)[0],
                bands=np.stack([dense(v) for v in pop]),
                band_local=np.stack([local(v,4)[0] for v in pop]))


def benefit(k,u,c):
    # R(K)-R(K+aU)=2 a G-a^2 H. Diagonals never act when scoring missing angles.
    a,b=quadratic(c)
    d=u.copy()
    np.fill_diagonal(d,0.)
    g=np.sum((a-k@b)*d)/W
    h=np.sum((d@b)*d)/W
    return float(g),float(h)


def responses(k0,k,c):
    u,d,v=np.linalg.svd(k-k0,full_matrices=False)
    directions=u*d
    result=[]
    for r in RANKS:
        result.append(benefit(k0,directions[:,:r]@v[:r],c))
    return np.array(result)


def root_stats(e,chosen,nobs,pop):
    """Compare prefix-observable with progressively more privileged controllers."""
    visible=e*chosen[:,None]
    prefix=cov(visible)
    # Fixed inverse-inclusion estimator exactly as in the first study.
    sparse=adapt(pop,prefix)
    # Reliable-pair shrinkage: a missing pair receives the shared prior,
    # surviving pairs weighted by support. All constants fixed before validation.
    rows=chosen.astype(np.float64)
    counts=rows.T@rows
    pair=(nobs*prefix+4*pop)/(counts+4)
    values,u=np.linalg.eigh(pair)
    noisy=(u*np.maximum(values,0))@u.T
    models=(sparse,noisy,.75*pop+.25*cov(e))
    off_diagonal=counts[np.triu_indices(W,k=1)]
    stats=dict(zero_pair=float((off_diagonal==0).mean()),
               one_pair=float((off_diagonal==1).mean()),pair_count=float(off_diagonal.mean()))
    return models,stats


def personalise(x,name,k0,pop):
    resid,observed,old,age,initial=trace(x,seed_of(name))
    half=len(resid)//2
    models,stats=root_stats(resid[:half],observed[:half],half,pop)
    c=cov(resid[half:])
    blocks=[responses(k0,dense(z),c) for z in models]
    return np.array(blocks),stats,(resid,observed,old,age,initial),c


PROFILE=("ipw","count","oracle")


def calibration(group):
    data,names,prior=group
    xsum=np.zeros((len(PROFILE),len(RANKS),2))
    k0=dense(prior)
    n=0
    for name in names:
        x=image(data,"train",name)
        n+=len(x)
        xsum+=personalise(x,name,k0,prior)[0]
    return xsum,n


def learned_scaling(pool,names,data,pop):
    tasks=[(data,names[i:i+12],pop) for i in range(0,len(names),12)]
    tot=np.zeros((len(PROFILE),len(RANKS),2))
    n=0
    for i,(mat,count) in enumerate(pool.map(calibration,tasks)):
        tot+=mat
        n+=count
        if (i+1)%75==0:
            print("GAIN_CALIBRATION",i+1,len(tasks),n,flush=True)
    return np.clip(tot[:,:,0]/np.maximum(1.e-15,tot[:,:,1]),0,1),n


def spectrum(v):
    q=v.reshape(len(v),-1)
    e=np.linalg.eigvalsh(q@q.T).clip(0)[::-1]
    if not e.sum()>0:
        return 0.,0.
    p=e/e.sum()
    return float(np.searchsorted(p.cumsum(),.9)+1),float(1/(p@p))


def temporal_summary(x,record,seed):
    """Factor current sparse-overwrite dynamics into first discovery and motion.

    Line histories are interventions, independent of provided labels. All
    controls reuse the exact same sequence of reads and feature grid.
    """
    r,m,old,age,initial=record
    init=(x[0]-initial)
    first=(m & (age==np.arange(2,len(x)+1)[:,None]))
    static=first[:,None]*init
    change=r*m[:,None]
    motion=change-static
    true=np.diff(x,axis=0)
    def mag(a):return float(np.mean(a*a))
    st,mo,co,all_e=mag(static),mag(motion),float(2*np.mean(static*motion)),mag(change)
    if not np.isclose(st+mo+co,all_e,rtol=1.e-5,atol=1.e-9):
        raise ArithmeticError("energy balance")
    # A controlled object with exactly two temporal degrees of freedom,
    # matched to subject-specific spatial appearance and motion scale.
    centered=x-x.mean(0)
    t=np.arange(len(x))
    basis=np.stack((np.sin(2*np.pi*t/32),np.cos(2*np.pi*t/32)),1)
    u=x[len(x)//3]-x[0]
    v=x[2*len(x)//3]-x[0]
    shift=(basis-basis[:1]).astype(np.float32)
    offset=shift[:,0,None,None]*u+shift[:,1,None,None]*v
    synthetic=x[:1]+offset*np.sqrt(mag(centered)/max(mag(offset),1.e-12))
    sr,sm,*_=trace(synthetic,seed)
    if not np.array_equal(m,sm):
        raise ValueError("control masks diverged")
    z=dict(static_energy=st,motion_energy=mo,cross_energy=co,total_energy=all_e,
           true_energy=mag(true),static_fraction=st/max(1.e-12,all_e))
    for key,a in (("synthetic_truth",np.diff(synthetic,axis=0)),("synthetic_update",sr*sm[:,None]),
                  ("real_truth",true),("real_update",change),("static_update",static)):
        z[key+"_r90"],z[key+"_effective"]=spectrum(a)
    z["full_motion_energy"]=mag(centered)
    return z


def histories(x,name,ref):
    # Conditional on the exact same patient and motion, distinct random
    # observation histories induce variation in sparse-overwrite updates.
    updates=[]
    errors=[]
    for j in range(1,5):
        r,m,old,*_=ref if j==1 else trace(x,seed_of(name,j))
        changes=r*m[:,None]
        updates.append(changes)
        errors.append(changes-r)
    u,e=np.stack(updates),np.stack(errors)
    mu=u.mean(0)
    exp=np.mean(u*u)
    var=np.mean(u.var(axis=0,ddof=1))
    bias=float(np.mean(e.mean(0)**2))-float(np.mean(e.var(axis=0,ddof=1)))/len(e)
    # Variance around the conditional action average, using R-1 denominator.
    return dict(law_energy=float(np.mean(mu*mu)-var/len(u)),
                action_variation=float(var),mean_energy=float(exp),
                est_bias=bias,est_variance=float(np.mean(e.var(axis=0,ddof=1))),est_mse=float(np.mean(e*e)))


def validate_case(args):
    data,i,name,pop,est,gains=args
    x=image(data,"val",name)
    k=est["k"]
    kernel_values,stats,record,c=personalise(x,name,k,pop)
    row=dict(case=i,frames=len(x),shared=risk(k,c),shared_local=risk(est["reg"],c),
             **stats,**temporal_summary(x,record,seed_of(name)),**histories(x,name,record))
    half=(len(x)-1)//2
    tail=record[0][half:].reshape(-1,7,8,W)
    bstat=np.array([cov(tail[:,j]) for j in range(7)])
    for key,par in (("common",np.broadcast_to(k,bstat.shape)),("band",est["bands"]),
                    ("common_local",np.broadcast_to(est["reg"],bstat.shape)),("band_local",est["band_local"])):
        q=[risk(a,b) for a,b in zip(par,bstat)]
        for j,score in enumerate(q):
            row[key+"_z"+str(j)]=score
        row[key+"_mean"]=float(np.mean(q))
    if abs(row["common_mean"]-row["shared"])>1.e-6:
        raise ValueError("depth integration mismatch")
    for j,arm in enumerate(PROFILE):
        for r,rank in enumerate(RANKS):
            g,h=kernel_values[j,r]
            scale=gains[j,r]
            row[f"{arm}_cal{rank}"]=row["shared"]-(2*scale*g-scale**2*h)
            row[f"{arm}_raw{rank}"]=row["shared"]-(2*g-h)
    return row


def contrast(rows,key,ref):
    q=np.array([r[ref]-r[key] for r in rows],dtype=np.float64)
    boot=np.random.default_rng(4921).integers(len(q),size=(5000,len(q)))
    return dict(reference=ref,reduction=float(q.mean()),wins=int((q>0).sum()),
                paired95=np.quantile(q[boot].mean(1),[.025,.975]).tolist())


def main(out,data,nproc):
    names,ref,digest=lock()
    summary={}
    # Checkpoint at data-reduction boundaries to avoid repeating full reads.
    with ProcessPoolExecutor(nproc) as pool:
        moments=out/"shared.npz"
        if not moments.exists():
            bands,n=train_moments(pool,data,names["train"])
            if n!=ref["train"]["frames"]:
                raise ValueError("train count")
            with (out/"shared.partial").open("wb") as f:
                np.savez_compressed(f,bands=bands,digest=digest)
            os.replace(out/"shared.partial",moments)
        idx=np.load(moments)
        if str(idx["digest"])!=digest:
            raise ValueError("different cohort")
        bands=idx["bands"]
        pop=bands.mean(0)
        matrices=estimators(bands)
        scale_file=out/"scale.json"
        if not scale_file.exists():
            scales,n=learned_scaling(pool,names["train"],data,pop)
            if n!=ref["train"]["frames"]:
                raise ValueError("fit count")
            write_json(scale_file,dict(digest=digest,scales=scales.tolist(),arms=PROFILE,ranks=RANKS))
        scales=np.array(json.loads(scale_file.read_text())["scales"])
        tasks=[(data,i,s,pop,matrices,scales) for i,s in enumerate(names["val"])]
        rows=[]
        for i,r in enumerate(pool.map(validate_case,tasks,chunksize=2)):
            rows.append(r)
            if (i+1)%100==0:
                print("CONTROL_VALIDATION",i+1,flush=True)
    if sum(row["frames"] for row in rows)!=ref["val"]["frames"]:
        raise ValueError("validation count")
    write_rows(out/"controls.csv",rows)
    means={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!="case"}
    paired={"band_mean":contrast(rows,"band_mean","shared"),
            "band_local_mean":contrast(rows,"band_local_mean","shared_local")}
    for arm in PROFILE:
        for rank in RANKS:
            for kind in ("cal","raw"):
                key=arm+"_"+kind+str(rank)
                paired[key]=contrast(rows,key,"shared")
    summary.update(split=digest,means=means,paired=paired,
       training_frames=ref["train"]["frames"],validation_frames=ref["val"]["frames"],
       notes="Last-read estimator only. Oracle has fully observed prefix for diagnosis. No test images.")
    write_json(out/"controls.json",summary)
    write_json(out/"complete.json",dict(split=digest,coverage={s:len(names[s]) for s in ("train","val")}))
    print("CONTROL_OK",{k:means[k] for k in ("shared","band_mean","ipw_cal112",
          "count_cal112","oracle_cal112","zero_pair","one_pair",
          "synthetic_truth_r90","synthetic_update_r90")},flush=True)


if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
