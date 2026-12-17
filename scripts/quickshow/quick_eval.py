"""Fast causal evaluation of 14-line acquisitions on cached polar videos.

Only unroll() produces estimates. It accepts sampled columns and locations,
never unsampled truth. evaluate() is for retrospective scoring only.

Single-case CLI: python quick_eval.py input.npz [--method h4] [--fit fit.npz]
input.npz requires truth [T,112,112], normalized to [-1,1], and masks
[T,112]. All times include the prefix (cold) frame. NumPy is the only
nonstandard module. Set OPENBLAS_NUM_THREADS=1 / MKL_NUM_THREADS=1 before
starting Python for small solves. This is not a reconstruction system.
"""
from __future__ import annotations
from pathlib import Path
import argparse, json, time
import numpy as np

# Frozen in teacher fit 332fb8178862bc6cc75bc5f343d50182cbcb07412236ec5192ff6d31e908dd55.
W=np.array([0.008604239501929964,0.0697446462672896,0.2908682837076774,0.6674115784045215,0.9202342845529732,0.6706738327551481,0.2923716601933585,0.0692380561503425,0.007832599346485497])
D=np.abs(np.subtract.outer(np.arange(112),np.arange(112)))
P=np.where(D<=4,((W+W[::-1])/2)[np.minimum(D+4,8)],0.)
RIDGE=1-P[0,0]
TYPES=("h4","walk","window")
FOLD='./fit.npz'


def _masks(mask):
    mask=np.asarray(mask)
    if mask.ndim!=2 or len(mask)<2 or mask.shape[1]!=112:
        raise ValueError("mask shape should be T x 112 (including frame 0)")
    if not (np.isin(mask,(0,1)).all() and np.all(mask.sum(1)==14)):
        raise ValueError("expected exactly 14 distinct angles at each frame")
    return mask.astype(bool,copy=False)


def indices(mask):
    mask=_masks(mask)
    return np.flatnonzero(mask).reshape(len(mask),14)%112


def gather(truth,idx):
    # Gather by angle, keeping physical depth order.
    return np.take_along_axis(truth,idx[:,None,:],axis=-1).astype(np.float64,copy=False)


def read_fit(path=None):
    path=Path(__file__).resolve().with_name("fit.npz") if path is None else Path(path)
    with np.load(path,allow_pickle=False) as ar:
        return {k:ar[k] for k in ('q','history','mean')}


def init(vals,j):
    # Linear interpolation, clamped at outer measured columns.
    a=np.arange(112)
    r=np.clip(np.searchsorted(j,a),1,len(j)-1)
    l=r-1
    w=np.clip((a-j[l])/(j[r]-j[l]),0.,1.)
    return vals[:,l]+(vals[:,r]-vals[:,l])*w[None]


def update(P0,j,reg):
    rows=P0[j]
    k=rows[:,j].copy()
    k.flat[::len(j)+1]+=reg
    return np.linalg.solve(k,rows)


def unroll(samples,idx,method='h4',fit=None):
    """Yield [depth,112], after the indicated frame has been observed."""
    idx=np.asarray(idx)
    samples=np.asarray(samples,np.float64)
    if not (idx.ndim==2 and idx.shape[1]==14 and len(idx)>=2 and samples.ndim==3
            and samples.shape[0]==len(idx) and samples.shape[1] in (56,112)
            and samples.shape[2]==14 and np.isfinite(samples).all()):
        raise ValueError("invalid samples or indices")
    if (idx.dtype.kind not in 'iu' or idx.min()<0 or idx.max()>=112 or
            np.any(np.diff(idx.astype(np.int64),axis=1)<=0)):
        raise ValueError("indices must be sorted nonrepeating integer angle sets")
    if method not in TYPES:
        raise ValueError(method)
    if method!='h4' and fit is None:
        fit=read_fit()
    if method=='walk':
        q=fit['q']
        cov=fit['history'][-112:,-112:].copy()
        nugget=np.trace(q)/112*1e-5
        g=update(cov,idx[0],nugget)
        cov-=cov[:,idx[0]]@g
    if method=='window':
        history=fit['history']
        if history.shape!=(336,336):
            raise ValueError("expect three time slots")
        mean=fit['mean']
        if samples.shape[1]==56:
            mean=mean.reshape(56,2,112).mean(1)
        nugget=np.trace(history)/336*1e-5
    u=init(samples[0],idx[0])
    yield u.copy()
    for t in range(1,len(samples)):
        j=idx[t]
        if method=='h4':
            g=update(P,j,RIDGE)
            u=u+(samples[t]-u[:,j])@g
        elif method=='walk':
            # Independent per-depth random walk with shared angular innovation.
            cov+=q
            g=update(cov,j,nugget)
            corr=cov[:,j]@g
            cov-=.5*(corr+corr.T)
            u=u+(samples[t]-u[:,j])@g
        else:
            start=max(0,t-2)
            offsets=112*(2+np.arange(start,t+1)-t)
            ix=(idx[start:t+1]+offsets[:,None]).reshape(-1)
            # Center by a train-fold average for each depth-angle coordinate.
            obs=samples[start:t+1].transpose(1,0,2).reshape(len(u),-1)
            centers=mean[:,ix%112]
            h=history[ix]
            w=h[:,ix].copy()
            w.flat[::len(ix)+1]+=nugget
            u=mean+(obs-centers)@np.linalg.solve(w,h[:,-112:])
        if not np.isfinite(u).all():
            raise FloatingPointError(t)
        yield u


def evaluate(truth,masks,method='h4',fit=None,depth=112):
    """Retrospective evaluator. Truth is never used for prediction except at the measurements."""
    tic=time.perf_counter()
    idx=indices(masks)
    if depth not in (56,112):
        raise ValueError("depth must be 56 or 112")
    target=np.asarray(truth)
    if target.shape!=(len(idx),112,112) or not np.isfinite(target).all() or np.max(np.abs(target))>1.001:
        raise ValueError("expected finite normalized polar data T x 112 x 112, range [-1,1]")
    sampled=gather(target,idx)
    if depth==56:
        sampled=sampled.reshape(len(idx),56,2,14).mean(2)
    estimates=unroll(sampled,idx,method,fit)
    next(estimates)
    loss=[]
    for t,u in enumerate(estimates,1):
        x=target[t].astype(np.float64,copy=False)
        if depth==56:
            x=x.reshape(56,2,112).mean(1)
        err=x-u
        # Score against actual measurements, not the uncertainty at the inputs.
        by_col=np.einsum('ij,ij->j',err,err)/depth
        absolute=np.abs(err).mean(0)
        free=~np.asarray(masks[t],bool)
        loss.append([by_col.mean(),by_col[free].mean(),absolute[free].mean()])
    raw=np.asarray(loss)
    if not np.isfinite(raw).all():
        raise FloatingPointError("invalid proxy")
    return dict(frames=len(raw),method=method,depth=depth,mse=float(raw[:,0].mean()),
                unmeasured_mse=float(raw[:,1].mean()),unmeasured_mae=float(raw[:,2].mean()),
                log_mse=float(np.log(np.maximum(raw[:,0],1e-12)).mean()),
                wall_ms=1000*(time.perf_counter()-tic)),raw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--method',choices=TYPES,default='h4')
    p.add_argument('--fit',type=Path)
    p.add_argument('--depth',type=int,default=112,choices=[56,112])
    args=p.parse_args()
    fit=None if args.method=='h4' else read_fit(args.fit)
    with np.load(args.source,allow_pickle=False) as a:
        result,_=evaluate(a['truth'],a['masks'],args.method,fit,args.depth)
    print(json.dumps(result,allow_nan=False))

if __name__=='__main__':
    main()
