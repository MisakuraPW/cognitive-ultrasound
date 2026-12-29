"""Factor history access out of reader dependence in 2128982.
One locked split of clips for the reader, complement for action fitting.
"""
from . import moments as m
from .projection import N, D
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import os,json,csv
from pathlib import Path

ARMS=('rich_global','linear_global','linear_cell','rich_cell','reads_global','reads_cell')
W=59
DIM=W+D


def grams(e,labels,fold):
    group=fold*N+labels
    target=m.outcomes(e)
    out=np.zeros((2*N,2,DIM,DIM))
    for s in e.blocks():
        f=group[s]
        for j,a in enumerate(('A','B')):
            p=m.packet(e,s,a)
            z=np.column_stack([np.ones(len(p)),p,target[s]])
            assert z.shape[1]==DIM
            for i,ix in enumerate(m.partition(f,N*2)):
                if len(ix):
                    u=z[ix]
                    out[i,j]+=(u.T*e.w[s][ix])@u
    assert np.all(out[:,:,0,0]>0)
    return out.reshape(2,N,2,DIM,DIM)


def solve(g,arm):
    # packet = old 8, current 14, paid 14, optional functions of these same values.
    features,where=arm.split("_")
    idx={"linear":np.arange(37),"rich":np.arange(59),
         "reads":np.r_[0,23:37]}[features]
    z=g if where=="cell" else g.sum(0,keepdims=True)
    h=z[...,idx,:][...,idx]
    right=z[...,idx,W:]
    d=np.diagonal(h,axis1=-2,axis2=-1)[...,1:]-h[...,0,1:]**2/h[...,0,:1]
    ii=np.arange(1,len(idx))
    h[...,ii,ii]+=.002*np.maximum(d,1.e-7)
    beta=np.linalg.solve(h,right)
    u=np.zeros((N,2,W,D))
    u[:,:,idx,:]=beta
    return u


def score(g,beta):
    # Both alternatives are evaluated with their own measured vector.
    q=np.concatenate((beta,np.broadcast_to(-np.eye(D),(N,2,D,D))),2)
    losses=((g@q)*q).sum((-2,-1))/g[:,:,0,0]/D
    if np.min(losses)<-1.e-10:
        raise ValueError("quadratic loss")
    return losses[:,1]-losses[:,0]


def evaluate(ev,g,betas,actions):
    # Freeze all decisions. Neither shared nor exclusive t+1 lines enter g.
    masks=actions[g]
    loss=np.empty((ev.n,len(ARMS),2))
    target=m.outcomes(ev)
    for s in ev.blocks(4096):
        for j,key in enumerate(("A","B")):
            x=m.packet(ev,s,key)
            x=np.column_stack((np.ones(len(x)),x))
            for r,u in enumerate(betas):
                pred=np.einsum("bi,bij->bj",x,u[g[s],j])
                loss[s,r,j]=np.mean((pred-target[s])**2,1)
    out=np.empty((len(ev.lengths),len(ARMS),len(ARMS)))
    d=np.empty_like(out)
    for i,p in enumerate(masks.T):
        for j in range(len(ARMS)):
            out[:,i,j]=m.vmean(loss[:,j,1]+p*(loss[:,j,0]-loss[:,j,1]),ev.video)
            d[:,i,j]=m.vmean(abs(p-masks[:,j]),ev.video)
    return out,d


def one(args):
    wide,p,b=args
    plan=m.plan(p,wide)
    ev=m.Events.read("train",b,plan)
    ids=np.arange(len(ev.lengths))%2
    np.random.default_rng(2701).shuffle(ids)
    fold=ids[ev.video]
    _,g,_,cuts=m.cells(ev,True)
    train=grams(ev,g,fold)
    betas=[[solve(train[k],arm) for arm in ARMS] for k in (0,1)]
    policies=[m.decide(np.column_stack([score(train[1-k],u) for u in betas[k]])) for k in (0,1)]
    z={}
    del ev,g,fold
    for split in ("val","test"):
        ev=m.Events.read(split,b,plan)
        _,g,_,_=m.cells(ev,True,cuts)
        z[split]=np.mean([evaluate(ev,g,betas[k],policies[k]) for k in (0,1)],axis=0)
    print("finished",wide,p,b,flush=True)
    return z


def report(codes,wide,origin=None):
    table=[]
    which='set' if wide else 'edge'
    for s in ('val','test'):
        loss,diverge=np.mean([code[s] for code in codes],axis=0)
        if origin is not None:
            with open(origin/(which+'-summary.csv'),encoding='utf-8-sig') as f:
                ref=next(float(row['mse']) for row in csv.DictReader(f)
                         if row['split']==s and row['arm']=='joint' and row['task']=='dual')
            assert len(loss)==500
            np.testing.assert_allclose(loss[:,0,0].mean(),ref,atol=1.e-11,rtol=1.e-9)
        for i,chooser in enumerate(ARMS):
            for j,reader in enumerate(ARMS):
                matched=loss[:,j,j]
                old=loss[:,i,j]
                penalty=old-matched
                pooled=penalty+loss[:,j,i]-loss[:,i,i]
                r=dict(split=s,comparison=which,policy=chooser,reader=reader,
                       mse=float(old.mean()),disagree=float(diverge[:,i,j].mean()),
                       matched_mse=float(matched.mean()),n=len(old))
                for k,d in (('penalty',penalty),('interaction',pooled)):
                    ci=m.paired(d)
                    r[k]=float(d.mean())
                    r[k+'_lo']=ci['lo']
                    r[k+'_hi']=ci['hi']
                table.append(r)
    return table


def main():
    out=Path(os.environ["P33_FOLDER"]);base=out.parent/"moments"
    cfg=json.loads((base/"ok.json").read_text())
    assert str(cfg["job"])=="2128891" and cfg["source"]["split"]==m.SPLIT
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for wide in (False,True):
            tasks=[(wide,p,b) for p in m.CENTERS for b in range(len(m.DEPTHS))]
            rows+=report(list(pool.map(one,tasks)),wide,base)
    m.write_rows(out/"summary.csv",rows)
    m.write_json(out/"ok.json",dict(revision=os.environ['P33_REV'],job=os.environ['SLURM_JOB_ID'],
              cohort=cfg['source'],primary=[ARMS[0],ARMS[2]],rows=len(rows),
              note="Follow-up on the same split. Prior risk reproduced before export."))
    print("COMPLETE",len(rows),flush=True)


if __name__=='__main__':
    main()
