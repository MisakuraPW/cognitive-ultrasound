"""Locked partial boundary correction, one-hop only. No future data in the sampler."""
import csv
import sys
from pathlib import Path
import numpy as np
from .phase3_blocks import B,L,T,seeds,inputs,build
from .phase3_readout import (SingleReplay, sources, case, contract, bundle, clock,
    atomic_json, read_json, digest, metrics, METRICS, project, fetch, commit_array,sha256)

CASES=(*range(16),*range(96,128))
ARMS=("serial","independent","repair")
MODES=("now","middle","equal","one_three")
SEG=("all","entry12","restart34","inside58","head","before","mixed")
ANCHOR="34c26286b8be87322b26a9908157ea3c7b1923d3c76f14120f7331a12f634df4"
FIX=2


def prefixes(arr):
    # Input index zero corresponds to physical time 1, never the cold frame.
    return arr.reshape((B,L)+arr.shape[1:])[1:,:FIX]


def patch_kernel(engine):
    jax=engine.jax
    def pair(previous,*args):
        def advance(h,obs):
            new=engine.kernel(h,*obs)[0]
            return new,new
        return jax.lax.scan(advance,previous,args)[1]

    def patch(first,*data):
        # The six replacement windows share the exact original outer keys and FIFO.
        corrected=jax.vmap(pair)(first[:-1,-1],*(prefixes(v) for v in data))
        return first.at[1:,:FIX].set(corrected)
    return jax.jit(patch)


def readouts(w,y):
    # t=1..31 shared. Project on t, including when two chunks supply the two slots.
    now=project(w[...,2:3],y[1:T+1])
    mid=project(w[1:,...,1:2],y[1:T])
    return now,mid,(now[:-1]+mid)*.5,(now[:-1]+3*mid)*.25


def regions():
    j=np.arange(T-1)
    phase=j%L
    later=j>=L
    return (j>=0,later&(phase<2),later&(phase>=2)&(phase<4),later&(phase>=4),
            ~later,phase==L-1,later&(phase==1))


def score(views,x,m):
    # Preserve one extra target for the original immediate 32-frame comparison.
    stats=[]
    for image in views:
        truth=x[1:len(image)+1]
        q=metrics(image,truth,m[1:len(image)+1])
        d=np.abs(np.diff(image-truth,axis=0)).mean((1,2,3))
        v=[]
        for idx in regions():
            v.append([*q[:T-1][idx].mean(0), d[:T-2][idx[1:]].mean()])
        stats.append(v)
        if len(image)==T:
            all32=np.array([*q.mean(0),d.mean()])
    return np.asarray(stats),all32


def run(arm,fn,m,y,cold,keys):
    serial,batched,fix=fn
    start=clock()
    init=cold["resume_posterior_samples"][:1] if arm=="serial" else seeds(m,y,cold)
    arrays=inputs(m,y,cold,keys)
    prep=clock()
    first=(serial if arm=="serial" else batched)(init,*arrays)
    output=fix(first,*arrays) if arm=="repair" else first
    w=np.asarray(output).reshape(T,112,112,3)
    views=readouts(w,y)
    end=clock()
    if arm=="repair":
        # Outside the measured interval. Original windows after the patch must be intact.
        untouched=np.ones((B,L),bool)
        untouched[1:,:FIX]=False
        np.testing.assert_array_equal(w[untouched.ravel()],np.asarray(first)[untouched])
    if not np.isfinite(w).all() or w.dtype!=np.float32:
        raise ValueError("invalid window")
    return views,dict(pack_s=prep-start,sync_read_s=end-prep,total_s=end-start)


def anchors(out):
    path=out.parent/"phase3-blocks-2009307"/"cases.csv"
    if sha256(path)!=ANCHOR:
        raise ValueError("old score reference identity")
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows={(int(r["case"]),r["arm"]):r for r in csv.DictReader(f) if r["section"]=="all"}
    if len(rows)!=80:
        raise ValueError("old reference rows")
    return rows


def main(out,data,ckpt):
    s=sources(out,data,ckpt)
    ref=anchors(out)
    key=contract(out,s,stage="seams",cases=list(CASES),steps=[8,16],arms=list(ARMS),
                 views=list(MODES),regions=list(SEG),fields=[*METRICS,"temporal_mae"],
                 warm=T,common=T-1,chunks=B,width=L,repair=FIX,anchor=ANCHOR)
    engines={k:SingleReplay(ckpt,k) for k in (8,16)}
    gpu=engines[8].jax.devices()[0].device_kind
    if "L20" not in gpu:
        raise ValueError("require L20 for timings")
    fns={k:(build(e,1),build(e,B),patch_kernel(e)) for k,e in engines.items()}
    preheat={}
    lines,times,arrays=[],[],[]
    order=[(k,a) for k in (8,16) for a in ARMS]
    for ix,i in enumerate(CASES):
        x,c,m,y,archive,tag=case(s,data,i)
        if len(x)<T+1:
            raise ValueError("too short for fixed blocks")
        args=(m,y,c,archive["keys"])
        if ix==0:
            for k,arm in order:
                views,cost=run(arm,fns[k],*args)
                if arm=="serial":
                    r=engines[k].run(c,m[:T+1],y[:T+1])
                    np.testing.assert_array_equal(r["keys"],archive["keys"][:T])
                    cost["max_diff"]=float(abs(r["images"][1:]-views[0]).max())
                preheat[f"{arm}{k}"]=cost
            atomic_json(out/"preheat.json",preheat)
            print("SEAMS_PREHEAT",preheat,flush=True)
        for j in range(len(order)):
            k,arm=order[(ix+j)%len(order)]
            path=out/"records"/f"{i}-{arm}-{k}.npz"
            identity=digest([key,tag,k,arm,gpu])
            stored=fetch(path,identity)
            if stored is None:
                views,cost=run(arm,fns[k],*args)
                v,a=score(views,x,m)
                if not np.isfinite(v).all() or not np.isfinite(a).all():
                    raise ValueError("metrics")
                stored=dict(values=v,full=a)
                commit_array(path,stored,source=identity,**cost)
            r=read_json(path.with_suffix(".json"))
            label=dict(case=i,steps=k,arm=arm,cohort="old16" if i<16 else "held32")
            times.append(dict(**label,gpu=gpu,position=j,pack_s=r["pack_s"],total_s=r["total_s"],
                              sync_read_s=r["sync_read_s"],dps_calls=k*(T+(B-1)*FIX*(arm=="repair"))))
            v,a=stored["values"],stored["full"]
            delta=None
            if i<16 and k==8 and arm!="repair":
                q=ref[i,arm+"8"]
                if tag!=q["source"]:
                    raise ValueError("different history")
                delta=max(abs(a[h]-float(q[f])) for h,f in enumerate((*METRICS,"temporal_mae")))
            lines.append(dict(**label,source=tag,old_max_error=delta,**dict(zip((*METRICS,"temporal_mae"),a))))
            arrays.append(v)
        print("SEAMS",ix+1,i,flush=True)
    # One array per cases.csv row, in that row order, before any aggregation.
    result=np.stack(arrays)
    if result.shape!=(288,4,7,6):
        raise ValueError("missing conditions")
    np.savez_compressed(out/"regions.npz",quality=result.astype("f"))
    bundle(out,"seams",lines,times,["preheat.json","regions.npz"])


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
