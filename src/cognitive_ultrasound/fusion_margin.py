"""Exact greedy prefixes on frozen score states, compared with the fixed U projection."""
from pathlib import Path
import sys
import numpy as np

from .fusion_bench import shared_info
from .fusion_eval import (policies,read,artifact,fetch,commit_array,read_json,digest,sha256,
                          bind,table,report_bundle,atomic_json,chosen,SCORE,SHA)
from .fusion_projection import SHARED

SOURCE="flow-student-belief-fusion-projection-1979034"
MAT="35b0974c131e5d32544aaf7a28d54e85d33305c2adee59fada130dab897c68ca"
FIELDS=("switch","gap","reversal","margin","span","certified","violation","lead","outside")


def compare(b,w,u,order):
    """Use actual sequential FP32 additions and correct for row shifts only via differences."""
    n,d=b.shape
    if (d!=112 or w.shape!=(n,d,d) or u.shape!=(d,d) or order.shape!=(n,14)
        or not all(np.isfinite(v).all() for v in (b,w,u))):
        raise ValueError("trajectory shape or nonfinite")
    rows=np.arange(n)
    truth=b.copy()
    fixed=b.copy()
    free=b.copy()
    used=np.zeros_like(b,bool)
    planned=used.copy()
    first=np.zeros(n,int)
    details=[]
    for k in range(14):
        active=~used
        j=np.where(active,truth,-np.inf).argmax(1)
        if not np.array_equal(j,order[:,k]):
            raise ValueError("real prefix not reproduced")
        f=np.where(active,fixed,-np.inf)
        i=f.argmax(1)
        swapped=i!=j
        g=f[rows,i].astype(float)-f[rows,j]
        delta=truth.astype(float)-fixed
        reverse=delta[rows,j]-delta[rows,i]
        span=np.where(active,delta,-np.inf).max(1)-np.where(active,delta,np.inf).min(1)
        margin=f[rows,i].astype(float)-np.partition(f,-2,axis=1)[:,-2]
        lead=truth[rows,j].astype(float)-truth[rows,i]
        if not np.allclose(reverse-g,lead,rtol=0,atol=1.e-10):
            raise ValueError("reversal identity")
        cert=margin>span
        if np.any(cert&swapped):
            raise ValueError("certified margin violated")
        # Separate free fixed-U plan, not forced to use the actual history within this frame.
        a=np.where(planned,-np.inf,free).argmax(1)
        changed=(first==0)&(a!=j)
        if np.any((first==0)&(i!=a)):
            raise ValueError("different plan before first mismatch")
        first[changed]=k+1
        planned[rows,a]=True
        free+=u[a]
        outside=~np.any(order==i[:,None],axis=1)
        details.append(np.column_stack((swapped,g,reverse,margin,span,cert,cert&swapped,lead,outside)))
        used[rows,j]=True
        truth+=w[rows,j]
        fixed+=u[j]
    overlap=(planned&used).sum(1)
    if not np.array_equal(np.argmax(np.stack(details,1)[:,:,0],1)[first>0]+1,first[first>0]):
        raise ValueError("divergence step")
    return dict(trace=np.stack(details,1),first=first,overlap=overlap)


def aggregate(i,q):
    first=q["first"]
    ov=q["overlap"]
    row=dict(case=i,n=len(first),overlap=ov.mean(),same_order=int((first==0).sum()),
             order_only=int(((ov==14)&(first>0)).sum()),changed_set=int((ov<14).sum()),
             **{f"first_{s}":int((first==s).sum()) for s in range(15)})
    detail=[dict(case=i,step=k+1,n=len(first),**dict(zip(FIELDS,v)))
            for k,v in enumerate(q["trace"].sum(0))]
    return row,detail


def run(out,data):
    from .hset_train import rollout
    import torch
    src,info=shared_info(out,data)
    proj=out.parent/SOURCE
    stats=read_json(proj/"projection.json")
    if (digest(info)!=SHARED or chosen(out.parent/SCORE)["weights"]!=SHA
        or stats["matrices_sha"]!=MAT or sha256(proj/"matrices.npz")!=MAT
        or read_json(proj/"model_run.json")["shared"]!=SHARED):
        raise ValueError("frozen origin")
    with np.load(proj/"matrices.npz",allow_pickle=False) as arrays:
        u=arrays["U"].astype(np.float32)
    from .belief_lock import locked
    _,base,_,_=locked(out,data)
    model,p,heads=policies(out,base,info)
    head=heads["score"]
    spec=dict(shared=SHARED,score=SHA,U=MAT,order=digest(info["names"][:64]),
              revision=(out/"revision.txt").read_text().strip())
    bind(out,spec)
    cases=[]
    rows=[]

    class Collector:
        def __init__(self):
            self.saved=[]
            self.assimilate=head.assimilate
        def plan(self,model,z):
            m,plan=head.plan(model,z)
            self.saved.append(plan)
            return m,plan

    for i,n in enumerate(info["names"][:64]):
        x,a,srcid=read(src,data,n,info)
        h=artifact(src,"actions_score",n)
        m=fetch(h,digest([srcid,{},"score"]))["mask"]
        path=artifact(out,"prefix",n)
        key=digest([srcid,spec,sha256(h)])
        q=fetch(path,key)
        if q is None:
            collector=Collector()
            x=torch.as_tensor(x[...,0],device=p.device)
            init=[torch.as_tensor(v[None],device=p.device) for v in
                (a["resume_posterior_samples"][...,-1],a["mask"],a["measurement"][...,0])]
            _,actual,_=rollout(model,collector,x,init,n,p)
            if not np.array_equal(actual.cpu().numpy(),m):
                raise ValueError("nonidentical archived score trajectory")
            b,w,order=[torch.cat(v).cpu().numpy() for v in zip(*collector.saved)]
            if not np.array_equal(np.sort(order,axis=1),np.nonzero(m[1:])[1].reshape(-1,14)):
                raise ValueError("order identity")
            q=compare(b,w,u,order)
            commit_array(path,q,source=key)
        item,detail=aggregate(i,q)
        rows.extend(detail)
        cases.append(item)
        print("MARGIN",i+1,flush=True)
    if sum(v["n"] for v in cases)!=4024 or len(rows)!=896:
        raise ValueError("missing decisions")
    table(out/"cases.csv",cases)
    table(out/"steps.csv",rows)
    report_bundle(out,["cases.csv","steps.csv","torch.json","model_run.json","revision.txt"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("MARGIN_OK",len(rows))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:3]))
