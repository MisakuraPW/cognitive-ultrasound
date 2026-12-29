"""Secondary question: whose variance predicts the value of a measurement?
Same history cells and action pairs as moments. No tuning and no neural weights.
"""
import csv
import os
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import moments as m

N=m.J*m.M
RIDGE=1.e-3
VARIANTS=("coin","measurement","reader","reversed","fixed_risk","linear_update")
D=m.D


def projection(u,s):
    """Linear predictor E[T|Y,g] within g, allowing ridge shrinkage.
    u and s describe all 14 paid columns Y followed by T.
    """
    p=len(u)-D
    c=s[:p,:p]
    cross=s[:p,p:]
    w=np.linalg.solve(c+RIDGE*max(np.trace(c)/p,1.e-10)*np.eye(p),cross)
    explained=np.sum(w*(2*cross-c@w))/D
    return u[:p],u[p:],w,explained


def train(ev,groups,fold,net,k):
    """Fit all conditional predictions on the fold disjoint from the fixed reader."""
    use=fold!=k
    z=m.packets(ev,net,k)[use]
    ids=m.partition(groups[use],N)
    w=ev.w[use]
    u,s=m.group_stats(z,w,ids)
    terms=m.terms(u,s)
    loc,delta,cross=terms.T
    risk=loc+delta+cross
    np.testing.assert_allclose(risk,[np.average(m.contrast(z[x]),weights=w[x]) for x in ids],
                               atol=1.e-10)
    vs=[]
    extracts=[]
    for j in ("A","B"):
        y=np.column_stack([ev.take(1,i)[use] for i in ("S",j)])
        assert y.shape[1]==14
        mu,sig=m.group_stats(np.column_stack([y,z[:,2*D:]]),w,ids)
        vs.append(sig[:,:14,:14].trace(axis1=1,axis2=2))
        pars=[projection(a,b) for a,b in zip(mu,sig)]
        extracts.append(tuple(np.stack(x) for x in zip(*pars)))
    scores=np.column_stack((np.zeros_like(risk),vs[0]-vs[1],-delta,-loc-delta,risk,
                            extracts[0][-1]-extracts[1][-1]))
    # Risk B - risk A = variance A - variance B plus the correction.
    np.testing.assert_allclose(scores[:,4],scores[:,2]+loc+2*delta+cross,atol=1.e-10)
    return m.decide(scores),extracts,scores,terms


def predict_linear(ev,key,g,pars):
    mean,centre,weight,gain=pars
    assert len(mean)==N
    y=np.column_stack([ev.take(1,i) for i in ("S",key)])
    preds=centre[g]+np.einsum("bi,bij->bj",y-mean[g],weight[g])
    return preds


def selected(prob,loss,video):
    l,r=loss.T
    return np.column_stack([m.vmean(r+p*(l-r),video) for p in prob.T])


def evaluate(ev,g,models,k,fitted):
    # First lock the entire action table using only g from known history.
    policy,extracts,scores,terms=fitted
    act=policy[g]
    a,b,t=np.split(m.packets(ev,models,k),3,1)
    p,q=[predict_linear(ev,key,g,params) for key,params in zip(("A","B"),extracts)]
    fixed=np.column_stack([((v-t)**2).mean(1) for v in (a,b)])
    linear=np.column_stack([((v-t)**2).mean(1) for v in (p,q)])
    drift=np.column_stack([m.vmean(abs(v-act[:,4]),ev.video) for v in act.T])
    return np.stack((selected(act,fixed,ev.video),selected(act,linear,ev.video),drift))


def run(args):
    out,wide,angle,depth=args
    name=("set" if wide else "edge")+"-"+str(angle)+"-"+str(m.DEPTHS[depth])
    def get(s):
        return m.Events.read(s,depth,m.plan(angle,wide))
    ev=get("train")
    ids=np.arange(len(ev.lengths))%2
    np.random.default_rng(2701).shuffle(ids)
    fold=ids[ev.video]
    _,groups,_,cuts=m.cells(ev,True)
    models=m.train_readers(ev,fold)
    fit=[train(ev,groups,fold,models,k) for k in range(2)]
    table=[]
    for k,(pol,_,score,terms) in enumerate(fit):
        for j,v in enumerate(score):
            table.append(dict(geometry=name,fold=k,group=j,bias=terms[j,0],
                        excess=2*terms[j,1]+terms[j,2],
                        **dict(zip(VARIANTS,v))))
    m.write_rows(out/(name+'-means.csv'),table)
    del ev,groups
    ans={}
    for split in ('val','test'):
        ev=get(split)
        _,g,_,_=m.cells(ev,True,cuts)
        ans[split]=np.mean([evaluate(ev,g,models,k,fit[k]) for k in (0,1)],axis=0)
    print('finished',name,flush=True)
    return ans


def make(rows,wide,orig=None):
    records=[]
    kind="set" if wide else "edge"
    for s in ("val","test"):
        fixed,linear,disagree=np.mean([row[s] for row in rows],0)
        if orig is not None:
            with open(orig/(kind+"-summary.csv"),encoding="utf-8-sig") as f:
                target={row["arm"]:float(row["mse"]) for row in csv.DictReader(f)
                        if row["task"]=="dual" and row["split"]==s}
            assert len(fixed)==500
            np.testing.assert_allclose(fixed[:,[0,3,4]].mean(0),
                    [target['coin'],2*target['coin']-target['marginals'],target['joint']],
                    rtol=1.e-10,atol=1.e-12)
        for j,arm in enumerate(VARIANTS):
            for reader,x in (("fixed",fixed),("linear",linear)):
                risk=x[:,j]
                r=dict(split=s,comparison=kind,reader=reader,policy=arm,
                       mse=float(risk.mean()),disagree_fixed=float(disagree[:,j].mean()))
                for ix in (1,2,4,5):
                    diff=x[:,ix]-risk
                    vals=m.paired(diff)
                    base=VARIANTS[ix]
                    r["gain_"+base]=float(diff.mean())
                    r["low_"+base]=vals["lo"]
                    r["high_"+base]=vals["hi"]
                records.append(r)
    return records


def main():
    d=Path(os.environ["P33_FOLDER"])
    upstream=d.parent/'moments'
    result=json.loads((upstream/'ok.json').read_text())
    assert str(result["job"])=="2128891" and result["source"]["split"]==m.SPLIT
    assert result["revision"]=="b8f1291de2d3219473d4bb4383630e83ab421bf6"
    data=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for wide in (False,True):
            tasks=[(d,wide,p,b) for p in m.CENTERS for b in range(len(m.DEPTHS))]
            data+=make(list(pool.map(run,tasks)),wide,upstream)
    m.write_rows(d/'summary.csv',data)
    m.write_json(d/'ok.json',dict(revision=os.environ["P33_REV"],job=os.environ["SLURM_JOB_ID"],
                  upstream=result["job"],cohort=result['source'],ridge=RIDGE,
                  rows=len(data),purpose="exploratory paired assessment across two readouts"))
    print('COMPLETE',len(data),flush=True)


if __name__=="__main__":
    main()
