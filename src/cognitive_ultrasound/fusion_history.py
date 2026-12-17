"""Paired one-step proposals under real F0/score histories. No branch enters history."""
from pathlib import Path
import sys
import numpy as np
from .fusion_eval import (read,artifact,fetch,commit_array,sha256,digest,atomic_json,official,
                          report_bundle,table,policies,reference_result,REF,locked)
from .fusion_bench import shared_info
from .hybrid_contract import sample
from .speedbench import measurements
from .preparation.common import read_json

TIMES=(3,10,24,48)
HIST=("f0","score")
OPTIONS=REF+("transplant",)


def source(root,data,info,n):
    x,a,src=read(root,data,n,info)
    refs={arm:reference_result(root,n,src,arm) for arm in HIST}
    if len(x)<=max(TIMES) or not np.array_equal(refs["score"]["keys"],refs["f0"]["keys"]):
        raise ValueError("history source")
    return x,a,refs,digest([src,[sha256(artifact(root,"replay_"+arm,n)) for arm in HIST],TIMES,OPTIONS])


def propose(out,data):
    import torch
    from .hset_train import from_cold, packed, process_noise, reveal, generator
    shared,info=shared_info(out,data)
    model,p,heads=policies(out,locked(out,data)[1],info)
    with torch.no_grad():
        for i,n in enumerate(info["names"][:64]):
            x,a,refs,key=source(shared,data,info,n)
            dest=artifact(out,"plans",n)
            if fetch(dest,key) is not None:
                continue
            x=torch.as_tensor(x[...,0],device=p.device)
            init=[torch.as_tensor(q[None],device=p.device) for q in
                (a["resume_posterior_samples"][...,-1],a["mask"],a["measurement"][...,0])]
            plans={}
            for arm,other in (HIST,HIST[::-1]):
                rng=generator(p.device,n,"online")
                z=from_cold(model,init,rng)
                for t in range(1,max(TIMES)+1):
                    pick=heads[arm].plan(model,z)[0]
                    if not np.array_equal(pick[0].cpu().numpy(),refs[arm]["masks"][t]):
                        raise ValueError("FM action mismatch")
                    if t in TIMES:
                        choices=[heads[h].plan(model,z)[0][0].cpu().numpy() for h in REF]
                        choices.append(refs[other]["masks"][t])
                        plans[f"{arm}_{t}"]=np.stack(choices)
                    if t<max(TIMES):
                        eps=process_noise(model,packed(model,z),rng)
                        z=heads[arm].assimilate(model,z,reveal(x[t:t+1],pick),pick,eps,p)
            commit_array(dest,plans,source=key)
            print("PLANS",i+1,flush=True)


def branch(engine,x,m,prior,seed):
    engine.adapter.state=engine.jax.tree_util.tree_map(lambda a:a,prior)
    if not np.array_equal(np.asarray(engine.adapter.state.seed),seed):
        raise ValueError("branch seed")
    return engine.step(sample(x,m),m,force=True,collect_action=True)[0]


def score(out,data,checkpoint):
    shared,info=shared_info(out,data)
    e=official(checkpoint,info)
    rows=[]
    for i,n in enumerate(info["names"][:64]):
        x,a,refs,key=source(shared,data,info,n)
        plans=fetch(artifact(out,"plans",n),key)
        for arm in HIST:
            path=artifact(out,"branch_"+arm,n)
            run=digest([key,arm,sha256(artifact(out,"plans",n))])
            values=fetch(path,run)
            if values is None:
                values={}
                e.adapter.restore(a)
                ref=refs[arm]
                for t in range(1,max(TIMES)+1):
                    prior=e.adapter.clone()
                    h=ref["masks"][t]
                    y=branch(e,x[t],h,prior,ref["keys"][t-1])
                    if not np.array_equal(y,ref["images"][t]):
                        raise ValueError("mainline mismatch")
                    if t in TIMES:
                        following=e.adapter.clone()
                        masks=plans[f"{arm}_{t}"]
                        if not np.array_equal(masks[OPTIONS.index(arm)],h):
                            raise ValueError("identity")
                        answers={h.tobytes():y}
                        for m in masks:
                            if m.tobytes() not in answers:
                                answers[m.tobytes()]=branch(e,x[t],m,prior,ref["keys"][t-1])
                        values[str(t)]=np.stack([answers[m.tobytes()] for m in masks])
                        e.adapter.state=following
                commit_array(path,values,source=run)
            for t in TIMES:
                masks=plans[f"{arm}_{t}"]
                free=~masks.any(0)
                for j,(m,img) in enumerate(zip(masks,values[str(t)],strict=True)):
                    q=measurements(x[t],img,np.broadcast_to(m[None,:,None],img.shape))
                    rows.append(dict(case=i,history=arm,t=t,proposal=OPTIONS[j],
                        columns=" ".join(map(str,np.flatnonzero(m))),common_mae=float(abs(img-x[t])[:,free].mean()),
                        common_count=int(free.sum()),**q))
        print("BRANCHES",i+1,flush=True)
    if len(rows)!=2560 or not all(r["actual_lines"]==14 for r in rows):
        raise ValueError("incomplete")
    table(out/"cases.csv",rows)
    atomic_json(out/"backend.json",dict(gpu=e.jax.devices()[0].device_kind,shared=digest(info),n=64,
                                       order=digest(info["names"][:64]),times=TIMES,options=OPTIONS))
    report_bundle(out,["backend.json","revision.txt","torch.json","cases.csv"])
    atomic_json(out/"complete.json",dict(count=len(rows),**read_json(out/'analysis_receipt.json')))
    print("HISTORY_OK",len(rows))


if __name__=="__main__":
    if len(sys.argv)==3:
        propose(*map(Path,sys.argv[1:]))
    else:
        score(*map(Path,sys.argv[1:]))
