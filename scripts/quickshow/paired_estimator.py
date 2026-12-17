"""Design-based two-phase estimator for a finite case pool.

The caller must fix the coefficient before observing the costly sample, and
select videos without replacement independently of both scores. Retrospective
two-arm contrasts are video-level, positive = candidate is better. A finite
pool standard error is not a confidence interval for future patients.
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
BETA=0.3726706661
SEED=20261217


def draw(size,n,seed=SEED):
    if not 2<=n<=size:
        raise ValueError('need at least two clips')
    return np.random.default_rng(seed).permutation(size)[:n]


def estimate(cheap,observed,indices,beta=BETA):
    # 1-D or [case, contrast]; preserve alignment and reject incomplete rows.
    x=np.array(cheap,dtype=np.float64)
    y=np.array(observed,dtype=np.float64)
    idx=np.asarray(indices)
    n=len(idx)
    if (idx.ndim!=1 or idx.dtype.kind not in 'iu' or n<2 or n!=len(set(map(int,idx))) or
        idx.min()<0 or idx.max()>=len(x) or x.ndim not in (1,2) or x[idx].shape!=y.shape
        or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(beta)):
        raise ValueError('unpaired, duplicated, invalid or missing video')
    r=y-beta*x[idx]
    correction=beta*(x.mean(0)-x[idx].mean(0))
    # n=N gives the exact population mean with no sampling error.
    scale=np.sqrt(max(0.,1./n-1./len(x)))
    return dict(n=n,pool=len(x),simple=y.mean(0),correction=correction,estimate=y.mean(0)+correction,
             se_finite_pool=scale*r.std(axis=0,ddof=1),
             se_simple=scale*y.std(axis=0,ddof=1),beta=beta)


def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    if not rows or len({r['case'] for r in rows})!=len(rows):
        raise ValueError('use one row per video')
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pool',type=Path,help='CSV, one row per unique case, fields case,delta_Q,ordered identically across runs')
    ap.add_argument('--n',type=int,default=32)
    ap.add_argument('--seed',type=int,default=SEED)
    ap.add_argument('--full',type=Path,help='CSV of exactly the requested cases. Fields case,delta_psnr')
    ap.add_argument('--beta',type=float,default=BETA)
    args=ap.parse_args()
    pool=read(args.pool)
    idx=draw(len(pool),args.n,args.seed)
    requested=[pool[j]['case'] for j in idx]
    if args.full is None:
        print(json.dumps(dict(cases=requested,seed=args.seed,n=len(idx),pool=len(pool),
                     beta=args.beta,notice='Freeze this sample before computing full PSNR.')))
        return
    full={r['case']:float(r['delta_psnr']) for r in read(args.full)}
    if set(requested)!=set(full):
        raise ValueError('full sample is not the preselected random subset')
    v=estimate([float(r['delta_Q']) for r in pool],[full[n] for n in requested],idx,args.beta)
    print(json.dumps(v,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
