"""One causal F0+score acquisition per video. Targets live only in the label store."""
from pathlib import Path
import time,sys
import numpy as np
from .selector_pair import inputs
from .fusion_eval import (read,artifact,fetch,commit_array,SHA,WEIGHT,read_json,
    atomic_json,digest,sha256,bind,fingerprint)
from .student_protocol import committed

CAP={"eval":64,"dev":48,"train":24}


def split(c,v,info):
    groups=dict(eval=info["names"][:96],dev=v["cases"][:32],train=c["groups"]["train"])
    names=sum(groups.values(),[])
    if list(map(len,groups.values()))!=[96,32,1024] or len(set(names))!=len(names) or set(names)&set(c["groups"]["test"]):
        raise ValueError("split")
    return groups


def starts(source,root,c,v,data,n,part):
    if part not in ("dev","train"):raise ValueError(part)
    return source(root,v if part=="dev" else c,data,n,part=="dev")


def windows(y,m):
    if m.dtype!=bool or y.shape!=(len(m),112,112) or not (m.sum(1)==14).all():
        raise ValueError("14 columns")
    if not np.isfinite(y).all() or np.any(y*~m[:,None]):
        raise ValueError("sparse values")
    ix=np.arange(len(m))[:,None]+np.arange(-2,1)
    valid=ix>=0
    return (np.where(valid[:,:,None,None],y[ix.clip(0)],0.),
            m[ix.clip(0)]&valid[:,:,None],valid)


def derived(z,y,m):
    mu=z.mean(1)
    prev=np.concatenate([mu[:1],mu[:-1]])
    innov=(y.reshape(len(m),56,2,112).mean(2)-prev)*m[:,None]
    innov[0]=0
    return mu,prev,mu-prev,innov


def acquire(net,head,x,init,n,neutral):
    import torch
    from .hset_train import generator,from_cold,process_noise,packed,reveal,tick
    rng=generator(x.device,n,"online")
    start=tick(x.device)
    state=from_cold(net,init,rng)
    states=[state[0]]
    masks=[init[1][0]]
    sparse=[init[2][0]]
    prep=tick(x.device)-start
    ms,extra,response=[],[],[torch.zeros_like(state[0,0])]
    mark=tick(x.device)
    for t in range(1,len(x)):
        m=head.plan(net,state)[0]
        if m.cpu().sum()!=14:raise ValueError("budget")
        ms.append(1000*(tick(x.device)-mark))
        y=reveal(x[t:t+1],m)
        prior=state
        mark=tick(x.device)
        noise=process_noise(net,packed(net,prior),rng)
        state=head.assimilate(net,prior,y,m,noise,None)
        end=tick(x.device)
        if neutral:
            y0=reveal(prior.mean(1).repeat_interleave(2,1),m)
            null=head.assimilate(net,prior,y0,m,noise,None)
            response.append((state-null).mean(1)[0])
            extra.append(1000*(tick(x.device)-end))
        states.append(state[0])
        masks.append(m[0])
        sparse.append(y[0])
        # Exclude the offline neutral branch from decision-path latency.
        mark=tick(x.device)-(end-mark)
    def array(a):return torch.stack(a).detach().cpu().numpy()
    vals=dict(z=array(states),mask=array(masks),y=array(sparse),action_ms=np.asarray(ms),
              init_s=prep,online_s=end-start-sum(extra[:-1])/1000)
    if neutral:vals.update(response=array(response),neutral_ms=np.asarray(extra))
    return vals


def bank(out,job):
    parent=out.parent/f"flow-student-belief-rb-cache-{job}"
    seal=read_json(parent/"complete.json")
    lock=read_json(parent/"model_run.json")
    index=read_json(parent/"index.json")
    if (seal!=dict(lock=digest(lock),index=digest(index)) or
            lock["score"]!=SHA or lock["f0"]!=WEIGHT or lock["cap"]!=CAP):
        raise ValueError("bank signature")
    return parent,lock,index,seal


def checked(p):
    meta=read_json(p/"model_run.json")
    idx=read_json(p/"index.json")
    rec=read_json(p/"complete.json")
    if rec!=dict(lock=digest(meta),index=digest(idx)):raise ValueError("archive")
    return meta,idx,rec


def item(parent,index,part,i):
    rec=index[part][i]
    path=parent/part/f"{i:04}.npz"
    if sha256(path)!=rec["sha"]:raise ValueError("changed bank")
    with np.load(path,allow_pickle=False) as f:
        a={k:f[k] for k in f.files}
    if not np.array_equal(a["y"],a["label"]*a["mask"][:,None]):raise ValueError("measurement")
    windows(a["y"],a["mask"])
    return a


def run(out,data):
    import torch
    from .predict_run import configure,environment,load,source,StudentFlow
    from .hset_train import Strategy
    start=time.monotonic()
    root,base,c,v,shared,info,old,_=inputs(out,data,"f0")
    groups=split(c,v,info)
    lock=dict(revision=(out/"revision.txt").read_text().strip(),groups=groups,
              fm_particles=4,nfe=2,lines=14,seed="online",cap=CAP,teacher=digest(c),
              eval_source=digest(info),f0=WEIGHT,score=SHA)
    bind(out,lock)
    if sha256(base/"selected.pt")!=WEIGHT or sha256(old/"selected.pt")!=SHA:
        raise ValueError("weights")
    device=configure(False,3)
    net=StudentFlow("a-large",stable=True)
    net.load_state_dict(load(base/"selected.pt")["model"])
    head=Strategy("score")
    head.load_state_dict(load(old/"selected.pt"))
    for h in (net,head):h.to(device).eval().requires_grad_(False)
    atomic_json(out/"torch.json",environment(device))
    index={}
    with torch.no_grad():
        for part,names in groups.items():
            records=index[part]=[]
            for i,n in enumerate(names):
                path=out/part/f"{i:04}.npz"
                key=digest([lock,part,i,n])
                if committed(path):
                    if read_json(path.with_suffix(".json"))["source"]!=key:raise ValueError("resume")
                else:
                    if part=="eval":
                        if fingerprint(data/"val"/n)!=info["files"][n]:raise ValueError("input")
                        x,cold,src=read(shared,data,n,info)
                        x=x[...,0]
                        init=[q[None] for q in (cold["resume_posterior_samples"][...,-1],
                              cold["mask"],cold["measurement"][...,0])]
                    else:
                        x,*init=starts(source,root,c,v,data,n,part)
                        x=x[:CAP[part]]
                    vals=acquire(net,head,torch.as_tensor(x,device=device),
                        [torch.as_tensor(q,device=device) for q in init],n,part=="eval")
                    if part=="eval":
                        original=fetch(artifact(shared,"actions_score",n),digest([src,{},"score"]))
                        np.testing.assert_array_equal(vals["mask"],original["mask"])
                    windows(vals["y"],vals["mask"])
                    np.testing.assert_array_equal(vals["y"],x*vals["mask"][:,None])
                    if not all(np.isfinite(z).all() for z in vals.values()):raise FloatingPointError(n)
                    commit_array(path,dict(**vals,label=x),source=key,frames=len(x))
                meta=read_json(path.with_suffix(".json"))
                records.append(dict(sha=meta["sha256"],frames=meta["frames"]))
                if i==0 or (i+1)%16==0:print("BANK",part,i+1,round(time.monotonic()-start,2),flush=True)
            if part=="eval" and sum(r["frames"]-1 for r in records)!=6031:raise ValueError("evaluation frames")
            atomic_json(out/"index.json",index)
    atomic_json(out/"complete.json",dict(lock=digest(lock),index=digest(index)))
    print("BANK_OK",[(k,len(v),sum(r["frames"] for r in v)) for k,v in index.items()],flush=True)


if __name__=="__main__":run(*map(Path,sys.argv[1:]))
