"""One target grid. Score only warm frames. Expose low/detail and time errors."""
import numpy as np
from .speedbench import measurements


def parts(x):
    return (x[:,::2]+x[:,1::2])*.5,(x[:,::2]-x[:,1::2])*.5


def measure_frames(x,y,m):
    if x.shape!=y.shape or not np.isfinite(y).all() or not np.array_equal(x.swapaxes(1,2)[m],y.swapaxes(1,2)[m]):
        raise ValueError("not measurement consistent")
    q=[measurements(a[...,None],b[...,None],np.broadcast_to(g[None,:,None],(112,112,1)))
       for a,b,g in zip(x[1:],y[1:],m[1:],strict=True)]
    return q


def metrics(x,y,m,z):
    return summarize(x,y,m,z,measure_frames(x,y,m))


def summarize(x,y,m,z,q):
    row={k:np.mean([r[k] for r in q]) for k in q[0]}
    err=y[1:]-x[1:]
    lo,hi=parts(err)
    floor=abs(parts(x[1:])[0]-z[1:].mean(1))
    free=~m[1:]
    def avg(v):return abs(v).mean(1)[free].mean()
    row.update(low_mae=avg(lo),detail_mae=avg(hi),locked_floor=avg(floor),
               temporal_mae=abs(np.diff(err,axis=0)).mean() if len(err)>1 else None,late_psnr=np.mean([r["psnr"] for r in q[-16:]]))
    d=abs(np.where(m[1:])[1].reshape(len(err),14,1)-np.arange(112)).min(1)
    for i,v in enumerate(np.array_split(abs(err),3,axis=1)):
        row[f"depth{i}"]=avg(v)
    for k,g in enumerate([d==1,(d==2)|(d==3),d>=4]):
        row[f"dist{k+1}"]=abs(err).mean(1)[g].mean() if g.any() else None
    return row
