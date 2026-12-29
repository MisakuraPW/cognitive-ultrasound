"""Per-video summaries and calibrated pair heads. No individual scans are exported."""
from pathlib import Path
import json
import time
import numpy as np
import torch
from cognitive_ultrasound.field_mechanism import write_json, write_rows


class Fits:
    """Ridge on odd paired differences. One head for each prespecified feature set.

    The quadratic sufficient statistics use one observation per matched event.
    No test labels or test normalisation. Do not interpret a fitted probe as deployed.
    """
    def __init__(self, reg=.003):
        self.reg=reg
        self.sums={}
        self.weights={}
        self.n=0

    def add(self, batch):
        # Use a single tensor reduction per head per video batch.
        y=batch["response"].reshape(-1,1).double()
        self.n+=len(y)
        for name,v in batch.items():
            if name=="response":
                continue
            x=torch.cat([v.reshape(len(y),-1).double(),y],1)
            m=(x.T@x).cpu().numpy()
            self.sums[name]=self.sums.get(name,0.)+m

    def lock(self,device):
        if self.n<=0:
            raise ValueError("no training observations")
        for name,g in self.sums.items():
            d=np.sqrt(np.maximum(np.diag(g)[:-1]/self.n,1.e-12))
            v=np.linalg.solve(g[:-1,:-1]/self.n/d[:,None]/d[None,:]+np.eye(len(d))*self.reg,
                              g[:-1,-1]/self.n/d)/d
            if not np.isfinite(v).all():
                raise ValueError(name)
            self.weights[name]=torch.as_tensor(v,device=device,dtype=torch.float32)
        return {k:v.cpu().tolist() for k,v in self.weights.items()}

    def predict(self, features):
        if set(features)!=set(self.weights):
            raise ValueError("missing probe")
        return {'fit_'+k:(v*self.weights[k]).sum(-1) for k,v in features.items()}


def describe(x):
    a=np.asarray(x,dtype=np.float64)
    return dict(mean=float(a.mean()),sd=float(a.std()),n=len(a),
                se=float(a.std(ddof=1)/np.sqrt(len(a))) if len(a)>1 else 0.)


def paired(x,seed=3391):
    a=np.asarray(x,dtype=float)
    rng=np.random.default_rng(seed)
    # Bootstrap entire videos or MRI source files, never frames or phases.
    u=a[rng.integers(0,len(a),(3000,len(a)))].mean(1)
    lo,hi=np.quantile(u,[.025,.975])
    return dict(**describe(a),lo=lo,hi=hi,wins=int((a>0).sum()))


def summary(path,n_cases,expected,ref="H32"):
    """Macro-average over complete videos, not the pooled majority of long clips."""
    parts=sorted(path.glob("part*.npz"))
    all_rows=[]
    details=[]
    moments={}
    fit_err=0.
    totals=0
    for p in parts:
        with np.load(p,allow_pickle=False) as a:
            x={k:a[k] for k in a.files}
        if not all(np.isfinite(v).all() for v in x.values()):
            raise ValueError("nonfinite "+str(p))
        # Matched event rows. 't' is zero-based, with a preceding and a following read.
        ids=x['case'].astype(int)
        cases,index,count=np.unique(ids,return_inverse=True,return_counts=True)
        for case,num in zip(cases,count):
            if num!=expected[case] or not np.array_equal(np.sort(x['t'][ids==case]),np.arange(1,num+1)):
                raise ValueError(("event mismatch",p,case,num))
        totals+=len(ids)
        def avg(values):
            return np.bincount(index,weights=values,minlength=len(cases))/count
        for key,v in x.items():
            if key.startswith('z_'):
                moments.setdefault(key,[]).extend(avg(v).tolist())
        fit_err=max(fit_err,float(x.get('z_var_identity',np.zeros(1)).max()))
        for j,kind in enumerate(("edge","block")):
            baseline=np.sign(x["gap_"+ref][:,j])
            deployed=np.sign(x["gap_E2"][:,j])
            losses={k[5:]:v[:,j,:].astype(np.float64) for k,v in x.items() if k.startswith("loss_")}
            base_loss=losses['dual']
            d=base_loss[:,1]-base_loss[:,0]
            for key in sorted(k for k in x if k.startswith("gap_")):
                arm=key[4:]
                margin=x[key][:,j]
                sign=np.sign(margin)
                flip=(sign!=baseline)
                # At a score tie the two actions are valued by equal randomisation.
                # The tie rate is also reported, never rounded into wins.
                a=dict(flip_ref=avg(flip),flip_two=avg(sign!=deployed),tie=avg(sign==0),
                       strict_flip=avg(sign*baseline<0),
                       abs_margin=avg(abs(margin)),oracle_room=avg(abs(d)),
                       disagreement_cost=avg(abs(d)*abs(sign-baseline)*.5),
                       against_two=avg((sign-deployed)*d*.5),
                       against_ref=avg((sign-baseline)*d*.5),
                       against_coin=avg(sign*d*.5),
                       wrong=avg((1-sign*np.sign(d))*.5),score_delta=avg(abs(margin-x["gap_"+ref][:,j])))
                for name,loss in losses.items():
                    delta=loss[:,1]-loss[:,0]
                    a["regret_"+name]=avg((abs(delta)-sign*delta)*.5)
                    a["picked_"+name]=avg(loss.mean(1)-.5*sign*delta)
                for key2 in ("swap","rmse","spread","crps"):
                    if key2+"_"+arm in x:
                        a[key2]=avg(x[key2+"_"+arm])
                for i,c in enumerate(cases):
                    all_rows.append(dict(case=int(c),events=int(count[i]),pair=kind,arm=arm,
                                         **{k:float(v[i]) for k,v in a.items()}))
    if not all_rows or totals!=sum(expected) or len(moments['z_energy'])!=n_cases or (
            sorted(r["case"] for r in all_rows if r["pair"]=="edge" and r["arm"]==ref)!=list(range(n_cases))):
        raise ValueError("incomplete cohort")
    # Give csv.DictWriter a common schema for optional endpoint diagnostics.
    keys=sorted(set().union(*(r.keys() for r in all_rows)))
    write_rows(path/"cases.csv",[{k:r.get(k,'') for k in keys} for r in all_rows])
    for pair in ('edge','block'):
        for arm in sorted(set(r['arm'] for r in all_rows)):
            g=[r for r in all_rows if r['pair']==pair and r['arm']==arm]
            r=dict(pair=pair,arm=arm,videos=len(g),events=totals)
            for k in keys:
                if k in ('case','events','pair','arm'):
                    continue
                r[k]=float(np.mean([v[k] for v in g])) if k in g[0] else ""
            for k in ("against_two","against_coin","against_ref"):
                info=paired([v[k] for v in g])
                r[k+"_lo"]=info["lo"]
                r[k+"_hi"]=info["hi"]
            details.append(r)
    write_rows(path/"summary.csv",details)
    stats={k:describe(v) for k,v in moments.items()}
    if fit_err>5.e-5 or stats['z_projection']['mean']>0:
        raise ValueError('consistency or variance diagnostic')
    write_json(path/"geometry.json",dict(terms=stats,var_max_error=fit_err))
    return dict(cases=n_cases,events=totals,solver=ref,
                max_variance_error=fit_err,projection=stats['z_projection']['mean'])
