"""Joint expected correction sets, no fitting or target access in the planner."""
from pathlib import Path
import sys
import numpy as np
from .hset_report import (contract, baseline, PREVIOUS, read, artifact, fetch, commit_array,
                          digest, atomic_json, read_json, compare, sha256, table, interval, report_bundle)

ARMS = dict(template=0., empirical=1., shrink=.5)


def covariance(z,p,weight):
    import torch
    e = (z-z.mean(1,keepdim=True)).flatten(1,2)
    c = e.transpose(1,2)@e
    scale = (c.diagonal(dim1=-2,dim2=-1).clamp_min(0)/p.diagonal()).sqrt()
    fixed = scale[:,:,None]*p*scale[:,None,:]
    return weight*c + (1-weight)*fixed


def plan_set(z,p,weight,trace=False):
    import torch
    p = p.to(z)
    c = covariance(z,p,weight)
    r = 1-p[0,0]
    p = p.expand(len(z),-1,-1)
    mask = torch.zeros(len(z),112,device=z.device,dtype=torch.bool)
    order, benefits = [], []
    for _ in range(14):
        g = p/(p.diagonal(dim1=1,dim2=2)+r)[:,None]
        score = 2*(c*g).sum(1)-c.diagonal(dim1=1,dim2=2)*g.square().sum(1)
        j = score.masked_fill(mask,-torch.inf).argmax(1)
        if trace:
            order.append(j)
            benefits.append(score)
        mask = mask.scatter(1,j[:,None],True)
        def column(x):
            return x.gather(2,j[:,None,None].expand(-1,112,1))
        v,u = column(g),column(c)
        cj = u.gather(1,j[:,None,None])
        c = c - v@u.transpose(1,2) - u@v.transpose(1,2) + cj*(v@v.transpose(1,2))
        p = p - v@column(p).transpose(1,2)
        c = (c+c.transpose(1,2))*.5
        p = (p+p.transpose(1,2))*.5
    if trace:
        return mask,torch.stack(order,1),torch.stack(benefits,1)
    return mask


class Fixed:
    def __init__(self,p,weight):
        self.p,self.weight=p,weight

    def plan(self,model,z):
        return plan_set(z,self.p,self.weight),None

    def assimilate(self,model,z,obs,mask,eps,p):
        from .predict_core import chart,integrate,packed
        return chart(model,integrate(model,packed(model,z),obs,mask,eps))


def collect(out,data):
    import torch
    from .hset_train import (rollout,assessment,Strategy,StudentFlow,load,configure,
                             matrices,environment,fingerprint)
    _,base,_,_,info,rec=contract(out,data,"fixed")
    device=configure(False,3)
    model=StudentFlow("a-large",stable=True)
    model.load_state_dict(load(base/"selected.pt")["model"],strict=True)
    model.to(device).eval().requires_grad_(False)
    p=torch.as_tensor(matrices(np.asarray(rec["kernel"]))[0]["joint"],device=device,dtype=torch.float32)
    atomic_json(out/"torch.json",environment(device))
    for i,n in enumerate(info["names"]):
        if fingerprint(data/"val"/n)!=info["files"][n]:
            raise ValueError("data changed")
        x,a,src=read(out.parent/PREVIOUS,data,n,info)
        path=artifact(out,"fm",n)
        key=digest([src,rec,ARMS])
        if fetch(path,key) is not None:
            continue
        saved=baseline(out,n,src)
        x=torch.as_tensor(x[...,0],device=device)
        init=[torch.as_tensor(q[None],device=device) for q in
              (a["resume_posterior_samples"][...,-1],a["mask"],a["measurement"][...,0])]
        ref=rollout(model,Strategy("original"),x,init,n,p,torch.as_tensor(saved["masks"],device=device))
        stats={}
        values={"reference":saved["masks"]}
        for arm,weight in ARMS.items():
            cand=rollout(model,Fixed(p,weight),x,init,n,p)
            stats[arm]=assessment(x,cand,ref)
            values[arm]=cand[1].cpu().numpy()
        commit_array(path,values,source=key,stats=stats)
        print("FIXED_FM",i+1,flush=True)


def evaluate(out,data,checkpoint):
    from .hybrid_casl import Official
    from .cross_casl import replay
    _,_,_,_,info,rec=contract(out,data,"fixed")
    if {f.relative_to(checkpoint).as_posix():sha256(f) for f in checkpoint.rglob("*") if f.is_file()}!=info["official"]:
        raise ValueError("checkpoint")
    engine=Official(checkpoint)
    gpu=engine.jax.devices()[0].device_kind
    rows=[]
    for i,n in enumerate(info["names"]):
        old=out.parent/PREVIOUS
        x,a,src=read(old,data,n,info)
        stamp=read_json(old/("back_pilot.json" if i<2 else "back_rest.json"))
        if stamp["device"]!=gpu or stamp["jax"]!=engine.jax.__version__ or stamp["fp32"]!="highest":
            raise ValueError("unpaired backend")
        ref=baseline(out,n,src)
        fp=artifact(out,"fm",n)
        fm=fetch(fp,digest([src,rec,ARMS]))
        if not np.array_equal(fm["reference"],ref["masks"]):
            raise ValueError("reference")
        for arm in ARMS:
            key=digest([src,rec,sha256(fp),arm])
            dest=artifact(out,arm,n)
            cand=fetch(dest,key)
            if cand is None:
                cand=replay(engine,x,a,fm[arm])
                if not np.array_equal(cand["keys"],ref["keys"]):
                    raise ValueError("noise")
                commit_array(dest,cand,source=key)
            if not np.array_equal(cand["masks"],fm[arm]) or not np.array_equal(cand["images"][0],ref["images"][0]):
                raise ValueError("evidence")
            row=dict(case=i,arm=arm,frames=len(x),**read_json(fp.with_suffix(".json"))["stats"][arm])
            for result in compare(x,dict(reference=ref,auto=cand)):
                tag="ref_" if result["arm"]=="casl/reference" else ""
                row.update({tag+k:v for k,v in result.items() if k not in ("arm","seed") and not (tag and k.startswith("d_"))})
            row.update(backend_s=float(cand["step_s"].sum()),ref_backend_s=float(ref["step_s"].sum()))
            rows.append(row)
        print("FIXED_BACKEND",i+1,flush=True)
    if len(rows)!=96 or not all(r["actual_lines"]==14 for r in rows):
        raise ValueError("invalid evaluation")
    table(out/"cases.csv",rows)
    stats={a:{k:interval([r[k] for r in rows if r["arm"]==a]) for k in rows[0] if k not in ("case","arm")} for a in ARMS}
    atomic_json(out/"summary.json",stats)
    atomic_json(out/"backend.json",dict(gpu=gpu,jax=engine.jax.__version__,reused=32,weights=ARMS))
    report_bundle(out,["revision.txt","model_run.json","torch.json","backend.json","cases.csv","summary.json"])
    atomic_json(out/"complete.json",dict(cases=32,rows=len(rows),**read_json(out/"analysis_receipt.json")))
    print("FIXED_OK",len(rows),flush=True)


if __name__=="__main__":
    if len(sys.argv)==3:
        collect(*map(Path,sys.argv[1:]))
    else:
        evaluate(*map(Path,sys.argv[1:]))
