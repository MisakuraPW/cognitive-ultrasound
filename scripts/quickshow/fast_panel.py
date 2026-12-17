"""Small CPU benchmark for *acquisition* policies, never for a generator change.

    python fast_panel.py snap1.npz snap2.npz ... --base f0 --csv results.csv

A file contains one case: normalized truth (T,112,112), masks (A,T,112)
and the same A arm names in 'arms' (a non-object Unicode array). T includes
the common cold frame. JSON and CSV contain no raw image, name or identifier.
Only the 14 revealed columns enter the two linear estimators. All pixels are
used to score a completed frame. This script does not charge for selecting masks.
"""
from __future__ import annotations
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, csv, json, time, hashlib, re
import numpy as np
from quick_eval import indices, gather, init, P, RIDGE, read_fit, unroll


def sha_mask(m):
    return hashlib.sha256(np.packbits(m,axis=1).tobytes()).hexdigest()


def _packed(tgt, idx, samples, fit):
    """Batch only the linear solves. Never mix data between time steps."""
    # The updates can be prepared from angle sets alone. Each step is causal.
    tt=np.arange(1,len(tgt))
    j=idx[1:]
    rows=P[j,:]
    mats=rows[np.arange(len(j))[:,None,None],np.arange(14)[None,:,None],j[:,None,:]]
    mats+=np.eye(14)*RIDGE
    kernels=np.linalg.solve(mats,rows)
    u=init(samples[0],idx[0])
    e=np.empty((len(idx)-1,2),dtype=np.float64)
    for i,t in enumerate(tt):
        u+=(samples[t]-u[:,idx[t]])@kernels[i]
        diff=u-tgt[t]
        e[i,0]=np.vdot(diff,diff)/diff.size
    cov,mean=fit['history'],fit['mean']
    reg=np.trace(cov)/336*1.e-5
    # t=1 has two time slots. No reflection or circular indexing.
    for first in range(1,len(tgt),24):
        ts=np.arange(first,min(first+24,len(tgt)))
        frames=ts[:,None]+np.arange(-2,1)[None]
        valid=np.repeat(frames>=0,14,axis=1)
        loc=idx[frames.clip(0)]+112*np.arange(3)[None,:,None]
        loc=loc.reshape(-1,42)
        y=samples[frames.clip(0)].transpose(0,2,1,3).reshape(len(ts),112,42)
        y-=mean[:,loc%112].transpose(1,0,2)
        y*=valid[:,None]
        H=cov[loc[...,None],loc[:,None,:]]
        H*=valid[:,None,:]*valid[:,:,None]
        H+=reg*np.eye(42)
        target=cov[loc,224:]*valid[:,:,None]
        pred=mean+y@np.linalg.solve(H,target)
        residual=pred-tgt[ts]
        e[ts-1,1]=np.einsum('tij,tij->t',residual,residual)/(112**2)
    if not (np.isfinite(e).all() and np.all(e>=0)):
        raise FloatingPointError('bad causal linear score')
    return e


def _per_frame(tgt,idx,samples,fit):
    """Compute both processes from the same sparse measurements."""
    g=[unroll(samples,idx,name,fit) for name in ('h4','window')]
    loss=np.empty((len(idx)-1,2),dtype=np.float64)
    for t,estimates in enumerate(zip(*g)):
        if not t:
            continue
        for k,estimate in enumerate(estimates):
            diff=estimate-tgt[t]
            loss[t-1,k]=np.vdot(diff,diff)/diff.size
    if not (np.isfinite(loss).all() and np.all(loss>=0)):
        raise FloatingPointError('non-finite causal loss')
    return loss


def dual(truth,mask,fit=None):
    """Return Q, its two components, per-frame losses, and CPU timings."""
    start=time.perf_counter()
    tgt=np.asarray(truth)
    idx=indices(mask)
    if (tgt.shape!=(len(idx),112,112) or tgt.dtype.kind not in 'fi' or
        not np.isfinite(tgt).all() or abs(tgt).max()>1.001):
        raise ValueError('expected finite [-1,1] data with T x 112 x 112')
    if fit is None:
        fit=read_fit()
    loss=_per_frame(tgt,idx,gather(tgt,idx),fit)
    q=-10*np.log10(np.maximum(loss,1e-12))
    result=dict(frames=len(idx),warm=len(idx)-1,mask=sha_mask(mask),h4_mse=float(loss[:,0].mean()),
                q_h4=float(q[:,0].mean()),q_window=float(q[:,1].mean()),Q=float(q.mean()),
                last16=float(q[-16:].mean()),ms=1e3*(time.perf_counter()-start))
    return result,loss


def run_panel(paths,base,fit=None):
    fit=read_fit() if fit is None else fit
    rows=[]
    names=None
    seen=set()
    for i,path in enumerate(paths):
        with np.load(path,allow_pickle=False) as data:
            x,a,m=data['truth'],data['arms'],data['masks']
        if a.dtype.kind!='U' or a.ndim!=1:
            raise ValueError('expected a vector of string names')
        arms=a.tolist()
        if (not len(a) or len(set(arms))!=len(arms) or base not in arms or
            any(not re.fullmatch('[a-zA-Z0-9_.-]{1,64}',s) or s[0] in '-.' for s in arms)):
            raise ValueError('invalid arm names')
        if names is not None and set(arms)!=names:
            raise ValueError('unpaired panel')
        names=set(arms)
        if m.shape!=(len(arms),len(x),112) or len(x)<2 or not np.all(m[:,0,:]==m[0,0,:]):
            raise ValueError('need one trajectory per arm, same number of frames and same cold action')
        fingerprint=hashlib.sha256(np.ascontiguousarray(x,dtype='<f4')).digest()
        if fingerprint in seen:
            raise ValueError('duplicate input video')
        seen.add(fingerprint)
        part=[dict(case=i,arm=name,**dual(x,mask,fit)[0]) for name,mask in zip(arms,m)]
        ref=part[arms.index(base)]
        for r in part:
            r.update(delta_Q=r['Q']-ref['Q'],delta_h4=r['q_h4']-ref['q_h4'],
                     delta_window=r['q_window']-ref['q_window'])
        rows+=part
    if not rows:
        raise ValueError('no cases')
    return rows


def stats(rows,base):
    # Per-video bootstrap for the difference of Q. Not a CASL confidence interval.
    out={}
    ix=np.random.default_rng(20261217)
    names=sorted({r['arm'] for r in rows})
    count=len(rows)//len(names)
    ii=ix.integers(0,count,(5000,count))
    for name in names:
        v=[r for r in rows if r['arm']==name]
        def m(k):
            return float(np.mean([r[k] for r in v]))
        d=np.array([r['delta_Q'] for r in v])
        lo,hi=np.quantile(d[ii].mean(1),[.025,.975])
        out[name]=dict(delta_Q=float(d.mean()),proxy_only_ci=[float(lo),float(hi)],
                delta_h4=m('delta_h4'),delta_window=m('delta_window'),
                component_signs_agree=bool(m('delta_h4')*m('delta_window')>0),
                mean_per_video_ms=m('ms'),wins=int((d>0).sum()))
    return dict(n=count,reference=base,score='Q is a proxy only. Do not report as CASL PSNR.',
                method='equal q_h4 and q_window; no fitted labels from the evaluated cases',rows=out)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('inputs',nargs='+',type=Path)
    ap.add_argument('--base',default='f0')
    ap.add_argument('--fit',type=Path)
    ap.add_argument('--csv',type=Path)
    args=ap.parse_args()
    tic=time.perf_counter()
    vs=run_panel(args.inputs,args.base,read_fit(args.fit))
    summ=stats(vs,args.base)
    if args.csv:
        with args.csv.open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(vs[0]))
            writer.writeheader()
            writer.writerows(vs)
    summ['wall_read_and_score_s']=time.perf_counter()-tic
    print(json.dumps(summ,allow_nan=False,indent=2))

if __name__=='__main__':
    main()
