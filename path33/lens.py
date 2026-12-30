"""Postprocess a frozen P33 replay. No model evaluation, raw scans or test case selection."""
import csv
import os
import time
import hashlib
import json
from pathlib import Path
import numpy as np

PARENT="6eb3e678bbd55674815782764daa1e1f565e0b45"
RULES=('E1','E2','E4','E8','H2','H4','H8','H16','H32')
INTERVENTIONS=('E2','H32','global','column','uncoupled','prior_read')
TRACE=(1,8,16,24,30)


def write_csv(p,rows):
    assert rows and all(set(r)==set(rows[0]) for r in rows)
    with open(p,'w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def npz(p,keys):
    with np.load(p,allow_pickle=False) as a:
        z={k:a[k] for k in keys}
        if not all(np.isfinite(v).all() for v in z.values()):
            raise ValueError('invalid array')
    return z


def geometry(x):
    # ... time x four particles x two fixed real candidate readout projections.
    if x.shape[1:]!=(33,4,2):
        raise ValueError(x.shape)
    x=x.astype('float64')
    mu=x.mean(2,keepdims=True)
    u=x-mu
    scale=np.sqrt((u[:,0]**2).sum(-1).mean(-1)).clip(min=1.e-12)
    dist=lambda a:np.linalg.norm(a,axis=-1)
    chord=dist(x[:,-1]-x[:,0]).sum(-1)
    step=dist(np.diff(x,axis=1))
    length=step.sum((1,2))
    # Avoid divisions by a near-zero chord. Zero motion has zero excess.
    excess=1.-np.divide(chord,length,out=np.ones_like(chord),where=length>1.e-10)
    assert (excess>=-1.e-10).all() and (excess<=1.).all()
    start=x[:,0:1]
    move=np.sqrt(((x[:,-1:]-start)**2).sum(-1).mean((1,2)))
    drift=dist(mu[:,-1,0]-mu[:,0,0])
    form=np.sqrt(((u[:,-1]-u[:,0])**2).sum(-1).mean(1))
    np.testing.assert_allclose(move**2,drift**2+form**2,atol=1e-9)
    return dict(start=scale,end=np.sqrt((u[:,-1]**2).sum(-1).mean(-1)),
                drift=drift,form=form,move=move,excess=excess,
                chord=chord/4,length=length/4)


def median_anchor(ids,ts,g,margin,pad):
    # No future loss, no model-vs-model disagreement and no test cases enter.
    feasible=np.zeros(len(ts),dtype=bool)
    for k in np.unique(ids):
        i=ids==k
        assert np.array_equal(np.sort(ts[i]),np.arange(1,1+i.sum()))
        feasible[i]=(ts[i]>pad)&(ts[i]<=i.sum()-pad)
    sel=np.flatnonzero(feasible)
    z=np.column_stack([g['start'],g['move'],g['excess'],abs(margin)])[sel]
    n=len(z)
    assert n>0
    # Equal weight to each coordinate's within-validation marginal rank.
    ranks=[]
    for col in z.T:
        v=np.sort(col)
        ranks.append((np.searchsorted(v,col)+np.searchsorted(v,col,side='right'))/(2*n))
    dist=np.abs(np.stack(ranks,1)-.5).sum(1)
    return sel[np.argmin(dist)],float(dist.min()),len(sel)


def trace_panel(folder,out):
    rows=[npz(folder/f'trace{b:03d}.npz',('case','t','trace','gap_E2')) for b in TRACE]
    ids,t,x,gap=[np.concatenate([r[k] for r in rows],0) for k in rows[0]]
    assert len(np.unique(ids))==sum(len(np.unique(a['case'])) for a in rows)
    geom=geometry(x)
    pad=12
    at,d,n=median_anchor(ids,t,geom,gap[:,0],pad)
    # Export normalized predicted coordinates, no subject identifiers,
    # absolute times, column indices, measurements, images, or per-case losses.
    z=x[at].astype(float)
    z=(z-z[0].mean(0,keepdims=True))/geom['start'][at]
    assert abs(np.linalg.norm(z[0])/2-1.)<1.e-6
    arr=[]
    for i,pts in enumerate(z):
        for k,(a,b) in enumerate(pts):
            arr.append(dict(s=i/32,particle=k+1,a=a,b=b))
    write_csv(out/'curve.csv',arr)
    b=next(b for b,r in zip(TRACE,rows) if np.any(r['case']==ids[at]))
    a=npz(folder/f'part{b:03d}.npz',('case','t','loss_dual',*['gap_'+k for k in RULES]))
    strip=[]
    for j in range(-pad,pad+1):
        loc=np.flatnonzero((a['case']==ids[at])&(a['t']==t[at]+j))
        assert len(loc)==1
        i=loc[0]
        if j==0:assert np.array_equal(a['gap_E2'][i],gap[at])
        # Independent A/B names are meaningless across frames, so align to H32.
        ref=np.sign(a['gap_H32'][i,0])
        delta=float(a['loss_dual'][i,0,1])-float(a['loss_dual'][i,0,0])
        z=dict(offset=j,ref_tied=int(ref==0),ref_advantage=ref*delta*1.e6)
        for key in RULES:z[key]=int(ref*np.sign(a['gap_'+key][i,0]))
        strip.append(z)
    write_csv(out/'agreement.csv',strip)
    pool=[]
    for name,v in geom.items():
        avg=np.array([v[ids==k].mean() for k in np.unique(ids)])
        pool.append(dict(stat=name,validation_video_mean=avg.mean(),event_median=np.median(v),
                         q10=np.quantile(v,.10),q90=np.quantile(v,.90),selected=v[at]))
    write_csv(out/'geometry.csv',pool)
    # Mean of within-video trajectories. Same pair of columns throughout a path.
    x=x.astype(float)
    centers=x.mean(2,keepdims=True)
    a=np.square(centers-centers[:,0:1]).sum(-1).squeeze(-1)
    u=x-centers
    b=np.square(u-u[:,0:1]).sum(-1).mean(-1)
    var=np.square(u).sum(-1).mean(-1)
    length=np.linalg.norm(np.diff(x,axis=1),axis=-1).mean(-1).cumsum(1)
    lens=np.column_stack((np.zeros(len(x)),length))
    profile=[]
    for j in range(33):
        data={'s':j/32}
        for key,outcome in [('center_d2',a),('relative_d2',b),('tr_var',var),('arc',lens)]:
            data[key]=float(np.mean([outcome[ids==k,j].mean() for k in np.unique(ids)]))
        profile.append(data)
    write_csv(out/'profile.csv',profile)
    return dict(trace_events=len(x),trace_videos=len(np.unique(ids)),candidates=n,distance=d)


def stable_profile(folder):
    # Stratify by the absolute *predicted* margin, within video. Use common
    # references across solver types, and never define strata by actual outcome.
    bins={}
    total=0
    seen=set()
    names=tuple(dict.fromkeys((*INTERVENTIONS,*RULES)))
    for part in sorted(folder.glob('part*.npz')):
        f=npz(part,('case','t','loss_dual',*['gap_'+k for k in names]))
        for cid in np.unique(f['case']):
            assert int(cid) not in seen
            seen.add(int(cid))
            sub=f['case']==cid
            n=int(sub.sum())
            assert n>=4 and np.array_equal(np.sort(f['t'][sub]),np.arange(1,n+1))
            total+=n
            for j,pair in enumerate(['edge','block']):
                gap=f['gap_H32'][sub,j].astype(float)
                base=np.sign(gap)
                scores={k:np.sign(f['gap_'+k][sub,j].astype(float)) for k in names}
                d=np.diff(f['loss_dual'][sub,j].astype(float),axis=-1)[:,0]*1e6
                for q,i in enumerate(np.array_split(np.argsort(np.abs(gap),kind='stable'),4)):
                    for key,sgn in scores.items():
                        v=sgn[i]
                        flags=[len(i),abs(gap[i]).mean(),(v*base[i]<0).mean(),(v==0).mean(),
                               (v!=scores['E2'][i]).mean(),(v*d[i]).mean()/2,
                               (abs(d[i])*abs(v-base[i])).mean()/2,(abs(d[i])).mean()/2]
                        bins.setdefault((pair,key,q+1),[]).append(flags)
    result=[]
    for (pair,arm,quartile),z in bins.items():
        v=np.array(z);n=len(z)
        assert n==len(seen)==500
        entry=dict(split=folder.name,pair=pair,arm=arm,quartile=quartile,
                   videos=n,events=int(v[:,0].sum()))
        for name,value in zip(('margin','strict_flip','tie','vs_E2','vs_coin','opportunity','oracle'),v.mean(0)[1:]):
            entry[name]=value
        result.append(entry)
    assert all(sum(r['events'] for r in result if r['pair']==pair and r['arm']==a)==total
               for a in names for pair in ['edge','block'])
    return total,result


def main():
    out=Path(os.environ['P33_FOLDER']);raw=out.parent/'echo'
    cfg=json.loads((raw/'ok.json').read_text())
    assert cfg['revision']==PARENT and str(cfg['job'])=='2128746' and cfg['task']=='echo'
    timing=time.monotonic()
    meta=trace_panel(raw/'val',out)
    assert meta['trace_events']==cfg['result']['sentinel']['events']
    rows=[]
    for s in ('val','test'):
        total,items=stable_profile(raw/s)
        assert total==cfg['result'][s]['events']
        rows.extend(items)
        meta[s]=total
    write_csv(out/'quartiles.csv',rows)
    m=dict(job=os.environ['SLURM_JOB_ID'],revision=os.environ['P33_REV'],
           parent_job=cfg['job'],parent_revision=PARENT,
           parent_digest=hashlib.sha256((raw/'ok.json').read_bytes()).hexdigest(),
           result=meta,elapsed=time.monotonic()-timing)
    (out/'ok.json').write_text(json.dumps(m,indent=2,allow_nan=False)+'\n')
    print('COMPLETE',meta,flush=True)


if __name__=='__main__':
    main()
