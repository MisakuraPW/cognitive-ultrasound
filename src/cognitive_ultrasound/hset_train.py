"""Small, cold-anchored, autonomous rollouts with label-only access to complete frames."""
import time
import sys
from pathlib import Path
import numpy as np
import torch
from .hset import Strategy, policy_loss, state_loss
from .hset_report import contract, baseline, chosen, BATCH, EPOCHS, TRAIN, DEV, PREVIOUS
from .belief_equation import matrices
from .predict_run import StudentFlow, configure, environment, source, load, save
from .predict_core import generator, chart, packed, cold, depth_chart, reveal, tick, process_noise
from .calibrate_fm import joint
from .cross_lock import artifact, fetch, commit_array, read
from .cross_fm import measure
from .predict_report import table
from .preparation.common import read_json, atomic_json, digest
from .provenance import sha256
from .speedbench import fingerprint


def batch(root,c,data,names,dev,cap,device):
    items=[]
    for n in names:
        x,*start=source(root,c,data,n,dev)
        items.append((x[:cap].copy(),*(a[0].copy() for a in start)))
    lengths=np.array([len(q[0]) for q in items])
    if lengths.min()<TRAIN:
        raise ValueError("too short")
    frames=np.stack([np.pad(q[0],((0,cap-len(q[0])),(0,0),(0,0))) for q in items])
    return [torch.as_tensor(v,device=device) for v in
            (frames,*(np.stack(a) for a in list(zip(*items))[1:]),lengths)]


def from_cold(model,init,key):
    return chart(model,cold(model,*init,4,key))


def train_loss(model,head,inputs,p,epoch,step):
    x,pair,mask,measured,lengths=inputs
    noise=generator(x.device,"hset",epoch,step)
    labels=generator(x.device,"prefix",epoch,step)
    z=from_cold(model,(pair,mask,measured),noise)
    objective=0.
    for t in range(1,TRAIN):
        if (t-1)%3==0:
            z=z.detach()
        m,plan=head.plan(model,z)
        y=reveal(x[:,t],m)
        truth=depth_chart(x[:,t])
        if plan is not None:
            objective=objective+policy_loss(plan,truth-z.detach().mean(1),p,labels)
        eps=process_noise(model,packed(model,z),noise)
        z=head.assimilate(model,z,y,m,eps,p)
        if head.gates is not None:
            objective=objective+5*state_loss(z,truth,m)
    return objective/(TRAIN-1)


@torch.no_grad()
def validate(model,head,items,p):
    x,pair,mask,obs,lengths=items
    noise=generator(x.device,"hset","dev")
    z=from_cold(model,(pair,mask,obs),noise)
    proxy=z.mean(1)
    losses=[]
    for t in range(1,x.shape[1]):
        m,_=head.plan(model,z)
        y=reveal(x[:,t],m)
        eps=process_noise(model,packed(model,z),noise)
        z=head.assimilate(model,z,y,m,eps,p)
        proxy=proxy+joint(proxy,y,m,p)
        truth=depth_chart(x[:,t])
        losses.append(torch.stack(((truth-proxy).square().mean((1,2)),
                                   (truth-z.mean(1)).abs().mean((1,2))),1))
    valid=torch.arange(1,x.shape[1],device=x.device)[None]<lengths[:,None]
    v=torch.stack(losses,1)
    result=((v*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True)).mean(0)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite validation")
    return result.tolist()


def train(out,root,c,v,data,record,model,head,p,device):
    opt=torch.optim.AdamW(head.parameters(),lr=.0015,weight_decay=.0001)
    latest=out/"last.pt"
    curve=[]
    if latest.exists():
        snap=load(latest)
        if snap["run"]!=digest(record):
            raise ValueError("wrong training receipt")
        curve=snap["curve"]
        head.load_state_dict(snap["head"])
        opt.load_state_dict(snap["opt"])
    if len(curve)<EPOCHS:
        dev=batch(root,v,data,v["cases"][:32],True,DEV,device)
        pool=[]
        for e in range(len(curve),EPOCHS):
            start=tick(device)
            head.train()
            order=torch.randperm(1024,generator=generator("cpu","order",e))
            losslog=[]
            for j,ix in enumerate(order.split(BATCH)):
                if not pool:
                    items=batch(root,c,data,[c["groups"]["train"][i] for i in ix.tolist()],False,TRAIN,device)
                    if j==0:
                        slots=[a.new_empty((1024,*a.shape[1:])) for a in items]
                    for storage,value in zip(slots,items):
                        storage[ix.to(device)]=value
                else:
                    items=[a[ix.to(device)] for a in pool]
                opt.zero_grad(set_to_none=True)
                value=train_loss(model,head,items,p,e,j)
                if not torch.isfinite(value):
                    raise FloatingPointError("train loss")
                value.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losslog.append(float(value.detach()))
                if j in (0,15,31,47,63):
                    print("H_TRAIN",e+1,j+1,losslog[-1],tick(device)-start,
                          torch.cuda.max_memory_allocated(),flush=True)
            if not pool:
                pool=slots
            mid=tick(device)
            proxy,mae=validate(model,head.eval(),dev,p)
            curve.append(dict(epoch=e+1,loss=float(np.mean(losslog)),proxy=proxy,mae=mae,
                              train_s=mid-start,dev_s=tick(device)-mid))
            save(out/f"epoch-{e+1}.pt",head.state_dict())
            save(latest,dict(run=digest(record),curve=curve,head=head.state_dict(),opt=opt.state_dict()))
            print("H_DEV",curve[-1],flush=True)
    table(out/"curve.csv",curve)
    best=min(curve,key=lambda a:a["proxy"])
    path=out/"selected.pt"
    save(path,load(out/f"epoch-{best['epoch']}.pt"))
    atomic_json(out/"selected.json",dict(run=digest(record),weights=sha256(path),epoch=best["epoch"],
                 dev_proxy=best["proxy"],parameters=sum(a.numel() for a in head.parameters()),
                 train_s=sum(a["train_s"] for a in curve),dev_s=sum(a["dev_s"] for a in curve),
                 peak_bytes=torch.cuda.max_memory_allocated()))


@torch.no_grad()
def rollout(model,head,x,init,n,p,forced=None,timings=None):
    key=generator(x.device,n,"online")
    z=from_cold(model,init,key)
    states=[]
    acts=[init[1][0]]
    durations=[]
    start=mark=tick(x.device)
    for t in range(1,len(x)):
        m,_=head.plan(model,z)
        # A host-available action precedes this frame's measurement.
        host=m.cpu()
        now=tick(x.device)
        durations.append(now-mark)
        if forced is not None:
            m=forced[t:t+1]
        y=reveal(x[t:t+1],m)
        mark=tick(x.device)
        eps=process_noise(model,packed(model,z),key)
        z=head.assimilate(model,z,y,m,eps,p)
        states.append(z[0])
        acts.append(m[0])
    wall=tick(x.device)-start
    z,m=torch.stack(states),torch.stack(acts)
    if not torch.isfinite(z).all() or not (m.sum(1)==14).all():
        raise ValueError("nonfinite state or wrong line count")
    if timings is not None:
        timings.extend(np.asarray(durations)*1000)
    a=np.array(durations[1:])*1e3
    stats=dict(action_ms=float(a.mean()),p95_ms=float(np.quantile(a,.95)),stream_s=wall)
    return z,m,stats


def assessment(x,cand,ref):
    z,m,row=cand
    u,h,base_times=ref
    row.update({"ref_"+k:v for k,v in base_times.items()})
    free=~(m[1:]|h[1:])
    truth=depth_chart(x[1:])
    for prefix,state,mask in (("fm_",z,m),("base_",u,h)):
        val=measure(state,truth,free)
        for j,k in enumerate(("mae","crps","sd")):
            row[prefix+k]=float(val[:,j].mean())
            row[prefix+"late_"+k]=float(val[-16:,j].mean())
        row[prefix+"own_crps"]=float(measure(state,truth,~mask[1:])[:,1].mean())
        row[prefix+"repeat"]=float((mask[2:]&mask[1:-1]).float().sum(1).mean())
        row[prefix+"coverage"]=float(mask[1:].unfold(0,8,1).any(-1).float().sum(1).mean())
    row["same"]=float((m[1:]&h[1:]).float().sum(1).mean())
    return row


def main(out,data,arm):
    root,base,c,v,info,record=contract(out,data,arm)
    device=configure(False,3)
    model=StudentFlow("a-large",stable=True)
    model.load_state_dict(load(base/"selected.pt")["model"],strict=True)
    model.to(device).eval().requires_grad_(False)
    torch.manual_seed(4071)
    head=Strategy(arm).to(device)
    p=torch.as_tensor(matrices(np.asarray(record["kernel"]))[0]["joint"],device=device,dtype=torch.float64)
    atomic_json(out/"torch.json",environment(device))
    if not (out/"selected.json").exists():
        train(out,root,c,v,data,record,model,head,p,device)
    rec=chosen(out)
    head.load_state_dict(load(out/"selected.pt"))
    head.eval()
    original=Strategy("original")
    for i,n in enumerate(info["names"]):
        if fingerprint(data/"val"/n)!=info["files"][n]:
            raise ValueError("data changed")
        x,cold_start,src=read(out.parent/PREVIOUS,data,n,info)
        path=artifact(out,"fm",n)
        key=digest([src,rec])
        if fetch(path,key) is not None:
            continue
        saved=baseline(out,n,src)
        x=torch.as_tensor(x[...,0],device=device)
        init=[torch.as_tensor(q[None],device=device) for q in
              (cold_start["resume_posterior_samples"][...,-1],cold_start["mask"],cold_start["measurement"][...,0])]
        ref=rollout(model,original,x,init,n,p,torch.as_tensor(saved["masks"],device=device))
        cand=rollout(model,head,x,init,n,p)
        row=assessment(x,cand,ref)
        commit_array(path,dict(actions=cand[1].cpu().numpy(),reference=ref[1].cpu().numpy()),source=key,stats=row)
        print("H_EVAL",arm,i+1,len(x),row["action_ms"],flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
