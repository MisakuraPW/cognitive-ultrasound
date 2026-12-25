"""E3/E4, event statistics only. All image coordinates are zero based."""
import hashlib
import json
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from cognitive_ultrasound.localprobe_data import A,B,U,L,extract
from cognitive_ultrasound.field_mechanism import lock,read,write_json

LAGS=(-8,-4,-2,-1,0,1,2,4,8,16,32)
STARTS=(16,40,64)
W=112
MIN=30
VERSION="e34-v1"
SPLITS=("train","val","test")


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for s in iter(lambda:f.read(2**20),b""):
            h.update(s)
    return h.hexdigest()


def protocol():
    names,stats,digest=lock()
    check([len(names[k]) for k in SPLITS]==[6985,500,500],"fold")
    return dict(version=VERSION,split=digest,revision=os.environ["E34_REV"],lags=LAGS,
                starts=STARTS,min_videos=MIN,stats=stats,unit="equal clip, uniform valid events inside clip",
                ci="paired video mean +/- 1.96 standard errors; pointwise",width=W)


def cached(folder,split):
    manifest=json.loads((folder/"ready.json").read_text())
    for f in ("locked.json",split+".npz"):
        check(sha(folder/f)==manifest[f],"cached file digest")
    info=json.loads((folder/"locked.json").read_text())
    meta=protocol()
    check(info["split"]==meta["split"] and info["B"]==B and info["L"]==L and info["U"]==U,"cache basis")
    with np.load(folder/(split+".npz")) as z:
        n,x=z["n"],z["x"]
    check(len(n)==meta["stats"][split]["videos"] and len(x)==n.sum()==meta["stats"][split]["frames"]
          and np.isfinite(x).all() and x.shape[1]==len(A),"cache coverage")
    return x,n,info


def feature(x,start):
    return .5*(x[:,start:start+12].mean(1)-x[:,start+12:start+24].mean(1))


def video(path):
    x=read(path)
    y=np.stack([feature(x,d) for d in STARTS],1)
    orig=extract(x)
    np.testing.assert_allclose(y[:,1,A],orig,atol=1e-6)
    y[:,1,A]=orig
    return y


def prepare(out,data,cache):
    names,stats,_=lock()
    meta=protocol()
    write_json(out/"protocol.json",meta)
    with ProcessPoolExecutor(max_workers=int(os.environ["SLURM_CPUS_PER_TASK"])-1) as pool:
        for split in SPLITS:
            raw,n,_=cached(cache,split)
            dst=np.lib.format.open_memmap(out/(split+".npy"),mode="w+",dtype="f",
                                        shape=(len(raw),3,W))
            offset=0
            for i,y in enumerate(pool.map(video,[data/split/f for f in names[split]],chunksize=4)):
                check(len(y)==n[i],"length drift")
                np.testing.assert_allclose(y[:,1,A],raw[offset:offset+len(y)],atol=1e-6)
                y[:,1,A]=raw[offset:offset+len(y)]
                dst[offset:offset+len(y)]=y
                offset+=len(y)
            check(offset==stats[split]["frames"],"incomplete data")
            dst.flush()
            del dst
            np.save(out/(split+"-n.npy"),n)
            print(split,len(n),offset,flush=True)
    write_json(out/"ready.json",dict(protocol=meta,hashes={p.name:sha(p) for p in out.glob("*.npy")}))


def indices(n,k,age=1):
    # Only t-age and t-age-1 are history. The optional subsequent observation is
    # at t+1 and used only for k >= 1. Clip boundaries are never padded.
    lo=max(age+1,-k)
    counts=np.maximum(n-lo-max(k,0),0)
    i=np.repeat(np.arange(len(n)),counts)
    t=np.arange(len(i))+(np.cumsum(n)-n+lo-(np.cumsum(counts)-counts))[i]
    return i,t,counts


def bins(x,c):
    return (x>c[0]).astype(np.uint8)+(x>c[1])


def cuts(x,t,age=1):
    h=x[t-age]
    delta=h-x[t-age-1]
    return np.stack([np.median(h,0),np.median(delta,0),*np.quantile(x[t],[1/3,2/3],axis=0),
                     np.median(np.abs(delta),0),np.median(np.abs(h),0)])


def events(x,t,c,age=1):
    h=x[t-age]
    delta=h-x[t-age-1]
    g=(h>c[0]).astype(np.uint8)*2+(delta>c[1])
    return g,bins(x[t],c[2:4]),np.abs(delta)>c[4],np.abs(h)>c[5]


def ci(x):
    a=np.asarray(x,dtype=np.float64)
    m=a.mean(axis=0)
    half=1.96*a.std(axis=0,ddof=1)/np.sqrt(len(a)) if len(a)>1 else np.full_like(m,np.nan)
    return m,m-half,m+half


if __name__=="__main__":
    prepare(*map(Path,sys.argv[1:]))
