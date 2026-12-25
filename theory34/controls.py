"""Fixed 13+1 controls. No trained policy, reconstruction or hidden target input."""
from pathlib import Path
import sys
import numpy as np
from common import (A,B,L,U,SPLITS,LAGS,MIN,bins,check,protocol,sha,cached,cuts,events,
                    ci,indices,write_json)

GRID=np.linspace(-1,1,81)
AGES=(1,4,8)
METRICS=("prior_mse","post_mse","gain_mse","gain_grid_crps","shift_mean2","integrated_abs_cdf")
STRATA=("all","slow","fast","low_contrast","high_contrast")
ANCHOR={49:48,70:69}


def summaries(x,u):
    # Both statistics only use predeclared common measurements.
    check(not set(B)&set(U+L) and len(set(B))==13 and u in U,"mask")
    w=1/(1+np.abs(np.array(B)-u))**2
    left=max(v for v in B if v<u)
    right=min(v for v in B if v>u)
    return {"pool":x[:,:13]@(w/w.sum()),
            "bracket":((right-u)*x[:,B.index(left)]+(u-left)*x[:,B.index(right)])/(right-left)}


def condition(x,shared,t,source,c,q,age,later,k):
    check(source in L and (not later or k>=1),"illegal evidence")
    h,j,fast,strong=events(x[:,A.index(source)],t,c,age)
    h=h*3+bins(shared[t],q)
    if later:
        h=h*3+bins(shared[t+1],q)
    return 3*h+j,fast,strong


def hist(i,key,m):
    counts=np.bincount(i*m+key,minlength=(int(i[-1])+1)*m).reshape(-1,m)
    return (counts>0).sum(0),counts.sum(0)


def estimate(i,count,key,y,m):
    weight=1./count[i]
    n,events_n=hist(i,key,m)
    w=np.bincount(key,weight,minlength=m)
    s=np.bincount(key,weight*y,minlength=m)
    # CDF on the frozen grid. Last point is exactly one for y in [-1,1].
    ix=np.searchsorted(GRID,y)
    g=len(GRID)
    f=np.bincount(key.astype("i")*g+ix,weight,minlength=m*g).reshape(m,g).cumsum(1)
    def pool(a):
        return np.repeat(a.reshape(m//3,3,-1).sum(1),3,axis=0)
    wm=pool(w).ravel()
    base=pool(s).ravel()/np.maximum(wm,1.e-14)
    post=s/np.maximum(w,1.e-14)
    F=pool(f)/np.maximum(wm[:,None],1.e-14)
    G=f/np.maximum(w[:,None],1.e-14)
    low=n<MIN
    post[low]=base[low]
    G[low]=F[low]
    return dict(mu0=base,mu1=post,F0=F,F1=G,train_videos=n,train_frames=events_n,weight=w,low=low)


def held(i,count,key,y,fast,strong,fit):
    a,b=fit["mu0"],fit["mu1"]
    F,G=fit["F0"],fit["F1"]
    n,frames=hist(i,key,len(a))
    # Integral of squared CDF error evaluated as a grid sum. The indicator
    # term cancels between conditions. No held-out refitting.
    dx=GRID[1]-GRID[0]
    z=(F-G)[:,::-1].cumsum(1)[:,::-1]
    crps=dx*((F*F-G*G).sum(1)[key]-2*z[key,np.searchsorted(GRID,y)])
    before,after=(y-a[key])**2,(y-b[key])**2
    scores=(before,after,before-after,crps,(b-a)[key]**2,(dx*np.abs(F-G).sum(1))[key])
    out=np.full((len(STRATA),len(count),len(scores)),np.nan)
    support=np.zeros(out.shape[:2],int)
    for j,mask in enumerate((np.ones(len(i),bool),~fast,fast,~strong,strong)):
        support[j]=np.bincount(i,weights=mask,minlength=len(count))
        ok=support[j]>0
        for f,v in enumerate(scores):
            out[j,ok,f]=np.bincount(i,weights=mask*v,minlength=len(count))[ok]/support[j,ok]
    stats=np.stack([ci(row[s>0]) if s.any() else np.full((3,len(scores)),np.nan)
                    for row,s in zip(out,support)])
    return dict(video_scores=out,intervals=stats,events=support,held_videos=n,held_frames=frames,
                low=(n<MIN)|fit["low"],low_strata=(support>0).sum(1)<MIN,
                backoff_fraction=float(fit["low"][key].mean()))


def designs(u):
    for k in LAGS:
        for later in ([False,True] if k>0 else [False]):
            for age in AGES:
                for src in L:
                    yield k,later,age,src,"pool"
                for src in (ANCHOR[u],45 if u==49 else 64):
                    yield k,later,age,src,"bracket"


def run(out,cache,u):
    meta=protocol()
    meta.update(target=u,B=B,L=L,ages=AGES,metrics=METRICS,strata=STRATA,
                order=["mean","lo","hi"],grid=GRID.tolist(),later="same B at t+1")
    write_json(out/"protocol.json",meta)
    for split in SPLITS:
        x,n,old=cached(cache,split)
        shared=summaries(x,u)
        if split=="train":
            thresholds={}
            for age in AGES:
                t=indices(n,0,age)[1]
                for s in L:
                    c=cuts(x[:,A.index(s)],t,age)
                    if age==1 and s==ANCHOR[u]:
                        np.testing.assert_allclose(c[:4],old["train"]["main"+str(U.index(u))]["cuts"],atol=1e-7)
                    thresholds[str(age)+"_"+str(s)]=c
                for mode,f in shared.items():
                    thresholds[str(age)+"_"+mode]=np.quantile(f[t],[1/3,2/3])
            np.savez(out/"cuts.npz",**thresholds)
        with np.load(out/"cuts.npz") as z:
            cut=dict(z)
        records=[]
        prev=None
        for k,later,age,s,mode in designs(u):
            if prev!=(age,k):
                i,t,count=indices(n,k,age)
                y=x[t+k,A.index(u)]
                prev=age,k
            c,q=cut[str(age)+"_"+str(s)],cut[str(age)+"_"+mode]
            key,fast,strong=condition(x,shared[mode],t,s,c,q,age,later,k)
            tag=f"k{k:+d}_later{int(later)}_age{age}_s{s}_{mode}"
            if split=="train":
                res=estimate(i,count,key,y,108 if later else 36)
            else:
                with np.load(out/("train_"+tag+".npz")) as f:
                    res=held(i,count,key,y,fast,strong,dict(f))
                check(np.isfinite(res["intervals"][0]).all(),"nonfinite pooled estimates")
                if later:
                    early=tag.replace("_later1_","_later0_")
                    with np.load(out/(split+"_"+early+".npz")) as pure:
                        check(np.array_equal(res["events"],pure["events"]),"different event sets")
                        diff=res["video_scores"]-pure["video_scores"]
                        res["later_delta"]=np.stack([ci(v[nv>0]) if nv.any() else np.full((3,len(METRICS)),np.nan)
                                                     for v,nv in zip(diff,res["events"])])
                if s==ANCHOR[u] and age==1 and mode=="pool":
                    # Prespecified middle-video trace for downstream diagnostics.
                    sel=i==len(n)//2
                    res.update(sample_t=t[sel]-n[:len(n)//2].sum(),sample_cell=key[sel],
                               sample_target=y[sel],sample_case=len(n)//2)
            np.savez(out/(split+"_"+tag+".npz"),**res)
            records.append(dict(tag=tag,k=k,later=later,age=age,source=s,target=u,mode=mode,
                          distance=abs(u-s),events=len(i),videos=int((count>0).sum()),
                          low_cells=int(res["low"].sum())))
            if len(records)%30==0:
                print(split,len(records),records[-1],flush=True)
        write_json(out/(split+".json"),records)
        if split=="val":
            write_json(out/"locked.json",dict(protocol=meta,train=sha(out/"train.json"),
                cuts=sha(out/"cuts.npz"),validation=sha(out/"val.json")))
    write_json(out/"complete.json",dict(lock=sha(out/"locked.json"),test=sha(out/"test.json")))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
