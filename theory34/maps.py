"""Full directed matrices. Empirical bins are fit on train and evaluated unchanged."""
import json
import sys
from pathlib import Path
import numpy as np
from common import (STARTS,LAGS,W,MIN,SPLITS,check,sha,write_json,protocol,indices,cuts,
                    bins,events,ci)

OFF=np.subtract.outer(np.arange(W),np.arange(W)).T
METRICS=("gain_mse","gain_cdf","shift_mean2","shift_cdf2","change_abs_cdf")
GUARDS=(1,2,4,8,16)


def inputs(cache,split):
    meta=json.loads((cache/"ready.json").read_text())
    check(meta["protocol"]==json.loads(json.dumps(protocol())),"wrong extraction")
    files=[cache/(split+x) for x in (".npy","-n.npy")]
    for p in files:
        check(sha(p)==meta["hashes"][p.name],"input digest")
    return tuple(np.load(p,mmap_mode="r") for p in files)


def design(x,n,d,c,k,later):
    check(not later or k>=1,"future leakage")
    i,t,counts=indices(n,k)
    z=x[:,d]
    h,r,fast,_=events(z,t,c[:,d])
    if later:
        h=3*h+bins(z[t+1],c[2:4,d])
    return i,t,counts,3*h+r,fast


def targets(y,c):
    # Last axis consists of three blocks for conditional mean and two CDF ordinates.
    return np.concatenate([y,y<=c[2],y<=c[3]],axis=1).reshape(len(y),-1).astype("f",copy=False)


def membership(cell,m):
    return np.eye(m,dtype="f")[cell].reshape(len(cell),-1)


def support(i,cell,m):
    # Exact independent-video support for each conditioning cell.
    videos=np.zeros((W,m),dtype=np.int64)
    for s in range(W):
        occupied=np.bincount(i*m+cell[:,s],minlength=(int(i[-1])+1)*m).reshape(-1,m)
        videos[s]=(occupied>0).sum(0)
    return videos


def train(x,n,d,c,k,later):
    i,t,count,key,_=design(x,n,d,c,k,later)
    m=36 if later else 12
    v=support(i,key,m)
    mass=np.zeros((W,m,1))
    sums=np.zeros((W,m,9*W))
    for a in range(0,len(t),4096):
        j=slice(a,a+4096)
        mat=membership(key[j],m)
        mat*=(1/count[i[j]])[:,None].astype("f")
        mass+=mat.sum(0,dtype="d").reshape(W,m,1)
        sums+=(mat.T@targets(x[t[j]+k],c)).reshape(sums.shape)
    # Collapse only the current evidence. The history and any t+1 reading stay fixed.
    parent_mass=mass.reshape(W,m//3,3,1).sum(2)
    parent_sum=sums.reshape(W,m//3,3,-1).sum(2)
    base=np.repeat(parent_sum/np.maximum(parent_mass,1.e-16),3,axis=1)
    plus=np.where((v>=MIN)[:,:,None],sums/np.maximum(mass,1.e-16),base)
    return dict(base=base.astype("f"),plus=plus.astype("f"),videos=v,low=v<MIN,
                mass=mass[...,0],frames=np.array(len(t)),valid_clips=np.sum(count>0),
                counts=count,events=np.stack([np.bincount(z,minlength=m) for z in key.T]))


def score(mat,y,b,p):
    # Per-video sums of (y-b)^2-(y-p)^2 with no event x source x target cube.
    w,m,f=b.shape
    hits=mat.sum(0).reshape(w,m,1)
    sums=(mat.T@y).reshape(w,m,f)
    diff=p-b
    gain=(diff*(2*sums-hits*(p+b))).sum(1).reshape(w,3,3,w)
    shift=(hits*(diff**2)).sum(1).reshape(w,3,3,w)
    tv=(hits*np.abs(diff)).sum(1).reshape(w,3,3,w)
    return np.stack((gain[:,0],gain[:,1:].mean(1),shift[:,0],shift[:,1:].mean(1),
                     tv[:,1:].mean(1))),hits.sum(1)[:,0]


def profiles(a,hits):
    # Same-depth signed offsets over available source columns, no circular wrap.
    idx=OFF.ravel()+W-1
    den=np.bincount(idx,np.broadcast_to(hits[:,None],OFF.shape).ravel())
    num=np.stack([np.bincount(idx,z.ravel()) for z in a])
    den[W-1]=0
    return np.divide(num,den,out=np.full_like(num,np.nan),where=den>0),den


def intervals(a):
    # Paired video intervals including per-offset support. Missing offsets remain missing.
    v=np.asarray(a,dtype="d")
    valid=np.isfinite(v)
    n=valid.sum(0)
    m=np.nansum(v,axis=0)/np.maximum(n,1)
    err=np.sqrt(np.nansum((v-m)**2,axis=0)/np.maximum(n*(n-1),1))
    return np.stack((n,np.where(n,m,np.nan),np.where(n>1,m-1.96*err,np.nan),
                     np.where(n>1,m+1.96*err,np.nan),(n<MIN).astype(float)))


def evaluate(x,n,d,c,k,later,fit):
    i,t,count,key,fast=design(x,n,d,c,k,later)
    b,p=fit["base"],fit["plus"]
    m=b.shape[1]
    v=support(i,key,m)
    arr=np.empty((int((count>0).sum()),len(METRICS),W,3,W),dtype="f")
    signed=[]
    signed_n=[]
    guard=[]
    sample=[]
    # Keep paired raw video outcomes at all spatial guards and signed distances.
    ix=np.flatnonzero(count)
    start=0
    for j,case in enumerate(ix):
        size=count[case]
        sl=slice(start,start+size)
        start+=size
        y=targets(x[t[sl]+k],c)
        mat=membership(key[sl],m)
        a,h=score(mat,y,b,p)
        arr[j]=a/size
        guard.append(np.stack([np.einsum("asdt,st->ad",arr[j],np.abs(OFF)>=g,optimize=False)
                               /(np.abs(OFF)>=g).sum() for g in GUARDS]))
        # Re-evaluate the identical held-out contrast on high/low past motion.
        # Only the source-matched depth is needed for signed displacement.
        cols=np.arange(9*W).reshape(3,3,W)[:,d].ravel()
        if j==0:
            small_b=np.ascontiguousarray(b[:,:,cols])
            small_p=np.ascontiguousarray(p[:,:,cols])
        mat.reshape(size,W,m)[:]*=fast[sl,:,None]
        hits=mat.sum(0).reshape(W,m,1)
        sums=(mat.T@np.ascontiguousarray(y[:,cols])).reshape(W,m,3*W)
        fg=((small_p-small_b)*(2*sums-hits*(small_p+small_b))).sum(1).reshape(W,3,W)
        high=np.stack([fg[:,0],fg[:,1:].mean(1)])
        all_gain=a[:2,:,d]
        nh=hits.sum(1)[:,0]
        pr=[profiles(q,r) for q,r in ((all_gain,h),(all_gain-high,h-nh),(high,nh))]
        signed.append([u for u,_ in pr])
        signed_n.append([r for _,r in pr])
        sample.append(np.stack([arr[j,:,s,:,u] for s,u in ((48,49),(69,70),(45,49),(64,70))]))
    # Do not expose source==target, including history or later measurement collisions.
    arr[:,:,np.arange(W),:,np.arange(W)]=np.nan
    mean,lo,hi=ci(arr)
    signed=np.asarray(signed)
    return dict(mean=mean,lo=lo,hi=hi,guards=guard,signed=signed,signed_events=signed_n,
                signed_ci=intervals(signed),motion_difference_ci=intervals(signed[:,2]-signed[:,1]),
                guards_ci=intervals(guard),anchors_ci=intervals(sample),
                anchors=sample,case_ids=ix,counts=count,frames=len(t),valid_clips=len(ix),
                videos=v,low=(v<MIN)|fit["low"],train_low_fraction=(
                    np.stack([np.bincount(z,minlength=m) for z in key.T])*fit["low"]).sum(1)/len(t))


def tasks():
    return [(k,False) for k in LAGS]+[(k,True) for k in LAGS if k>0]


def main(out,cache,d):
    meta=protocol()
    meta.update(source_depth=STARTS[d],metrics=METRICS,guards=GUARDS,offsets=list(range(1-W,W)),
                modes=["no_later","plus_t1"],strata=["all","low_past_motion","high_past_motion"])
    write_json(out/"protocol.json",meta)
    for split in SPLITS:
        x,n=inputs(cache,split)
        if split=="train":
            c=cuts(x,indices(n,0)[1])
            np.save(out/"cuts.npy",c)
        else:
            c=np.load(out/"cuts.npy")
        summary={}
        for k,later in tasks():
            tag=("plus1" if later else "pure")+f"_k{k:+d}"
            dest=out/(split+"_"+tag+".npz")
            if split=="train":
                z=train(x,n,d,c,k,later)
            else:
                with np.load(out/("train_"+tag+".npz")) as f:
                    z=evaluate(x,n,d,c,k,later,dict(f))
                check(np.isfinite(z["mean"][:,:,0,:][:,OFF!=0]).all(),"invalid off-diagonal")
                check(np.isfinite(z["guards"]).all(),"invalid guards")
                if later:
                    with np.load(out/(split+f"_pure_k{k:+d}.npz")) as pure:
                        check(np.array_equal(z["case_ids"],pure["case_ids"]),"unpaired cases")
                        for name in ("guards","anchors","signed"):
                            z["later_delta_"+name]=intervals(np.asarray(z[name])-pure[name])
            np.savez(dest,**z)
            summary[tag]=dict(videos=int(z["valid_clips"]),events=int(z["frames"]),
                              low_cells=int(z["low"].sum()),sha256=sha(dest))
            print(split,tag,summary[tag],flush=True)
        write_json(out/(split+".json"),summary)
        if split=="val":
            write_json(out/"locked.json",dict(protocol=meta,cuts=sha(out/"cuts.npy"),
                train=sha(out/"train.json"),validation=sha(out/"val.json")))
    write_json(out/"complete.json",dict(lock=sha(out/"locked.json"),test=sha(out/"test.json")))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
