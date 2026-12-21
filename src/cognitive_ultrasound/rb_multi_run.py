"""Matched multi-scale readers on the frozen score trajectory."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from .rb_multiscale import Multi, seed_history
from .rb_testbank import (evaluate,finish,configure,environment,load,digest,sha256,read_json,
                          atomic_json,bind,table,PREFIX,raw)
from .rb_cohort import Cohort,SEAL
from .rb_test import TestBank,JOB
from .rb_memory import training,checked,TAIL,schedule,save,snapshot,restore,tick

LIMIT=72
KEYS=("y","mask","z","label")


def tensors(a):
    return {k:torch.as_tensor(a[k],dtype=torch.bool if k=="mask" else torch.float32) for k in KEYS}


def sample(raw,plan,dev):
    rows=[]
    starts=[]
    for k,s in plan:
        a=raw[k]
        i=s-1
        y,m,z,x=[a[j] for j in KEYS]
        starts.append(seed_history(y,m,z,i) if i else (y.new_zeros(8,56,112),
                      y.new_zeros(2,56,112),y.new_full((112,),32),z[0]))
        rows.append([v[i:i+12] for v in (y,m,z,x)])
    def stack(v):return tuple(torch.stack(q).to(dev) for q in zip(*v))
    return stack(rows),stack(starts)


def clip(net,sample):
    (y,m,z,x),e=sample
    state=None
    losses=[]
    for j in range(12):
        with torch.set_grad_enabled(j>=4):
            pred,e,state=net(y[:,j],m[:,j],z[:,j],e,state)
            if j>=4:losses.append((pred-x[:,j]).square().mean()*112/98)
    return torch.stack(losses).mean()


@torch.no_grad()
def validate(net,dev,device):
    net.eval()
    vals=[]
    for i in range(0,len(dev),8):
        batch=dev[i:i+8]
        y,m,z,x=[torch.nn.utils.rnn.pad_sequence([a[k] for a in batch],batch_first=True).to(device) for k in KEYS]
        e=h=None
        scores=[]
        for j in range(y.shape[1]):
            yhat,e,h=net(y[:,j],m[:,j],z[:,j],e,h)
            if j:scores.append(10*torch.log10(4/(x[:,j]-yhat).square().mean((1,2)).clamp_min(1e-12)))
        mat=torch.stack(scores,1).cpu().numpy()
        vals.extend(float(v[:len(a["z"])-1].mean()) for a,v in zip(batch,mat))
    if len(vals)!=100 or not np.isfinite(vals).all():raise ValueError("validation")
    return vals


def fit(out,lock,device,net,train,dev):
    p=out/"state.pt"
    sig=digest(lock)
    opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.0001)
    st=restore(p,net,opt,sig) if p.exists() else dict(signature=sig,curve=[],scores=[],best=-1.e9,bad=0)
    lengths=[len(a["z"])-3 for a in train]
    for epoch in range(len(st["curve"])+1,LIMIT+1):
        if st["bad"]>=8:break
        net.train()
        lr=float(2e-5+9e-5*(1+np.cos(np.pi*(epoch-1)/(LIMIT-1))))
        for g in opt.param_groups:g["lr"]=lr
        t=tick(device)
        plan=schedule(lengths,epoch,lock["seed"])
        losses=[]
        for j in range(0,len(plan),4):
            opt.zero_grad(set_to_none=True)
            loss=clip(net,sample(train,plan[j:j+4],device))
            if not torch.isfinite(loss):raise FloatingPointError("multi loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach().item())
            if j==0 or (j+4)%512==0:print("MULTI_TRAIN",epoch,j+4,losses[-1],flush=True)
        u=tick(device)
        scores=validate(net,dev,device)
        val=float(np.mean(scores))
        st["bad"]=0 if val>st["best"]+.01 else st["bad"]+1
        if val>st["best"]:
            st.update(epoch=epoch,best=val)
            save(out/f"best-{epoch}.pt",net.state_dict())
        st["scores"].append(scores)
        st["curve"].append(dict(epoch=epoch,lr=lr,train_s=u-t,dev_s=tick(device)-u,
                                loss=np.mean(losses),dev=val,plan=digest(plan)))
        snapshot(p,net,opt,st)
        print("MULTI_DEV",epoch,val,st["bad"],flush=True)
    table(out/"curve.csv",st["curve"])
    table(out/"dev100.csv",[dict(case=i,epoch=e,psnr=x) for e,s in enumerate(st["scores"],1) for i,x in enumerate(s)])
    name=f"best-{st['epoch']}.pt"
    atomic_json(out/"selected.json",dict(signature=sig,epoch=st["epoch"],best=st["best"],file=name,
        sha=sha256(out/name),stop="patience" if st["bad"]>=8 else "budget",updates=len(st["curve"])*512))


def regions(x,p,m):
    err=np.abs(x[1:]-p[1:])
    mask=m[1:]
    ix=np.nonzero(mask)[1].reshape(len(mask),14)
    d=np.abs(ix[:,:,None]-np.arange(112)).min(1)
    v=err.mean(1)
    row={}
    for name,sel in (("d1",d==1),("d23",(d>=2)&(d<=3)),("d4",d>=4)):
        row[name+"_n"]=int(sel.sum())
        row[name+"_mae"]=float(v[sel].mean()) if sel.any() else None
    for i,g in enumerate(np.array_split(err,3,axis=1)):
        row[f"depth{i}_mae"]=float(g.mean(1)[~mask].mean())
    return row


@torch.no_grad()
def infer(net,a,device):
    y,m,z=[t.to(device) for t in list(tensors(a).values())[:3]]
    e=h=None
    images=[]
    dt=[]
    for obs,mask,chart in zip(y,m,z):
        start=tick(device)
        pred,e,h=net(obs[None],mask[None],chart[None],e,h)
        dt.append(tick(device)-start)
        images.append(pred)
    return torch.cat(images).cpu().numpy(),np.array(dt)*1000


def main(out,data,arm,seed):
    t0=perf_counter()
    device=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("card")
    atomic_json(out/"device.json",environment(device))
    torch.manual_seed(seed)
    net=Multi(arm).to(device)
    cohort=Cohort(out,data)
    tail=out.parent/f"{PREFIX}tail-{TAIL}"
    source,records,receipt=checked(tail)
    if source["seal"]!=cohort.meta["seal"] or source["cap"]!=64 or len(records)!=1024:raise ValueError("train")
    lock=dict(revision=(out/"revision.txt").read_text().strip(),seed=seed,arm=arm,
        parameters=sum(p.numel() for p in net.parameters()),clips=2,burn=4,targets=8,
        batch=4,patience=8,delta=.01,epochs=LIMIT,dev="warm PSNR dev100",
        cohort=SEAL,tail=receipt,test=JOB)
    bind(out,lock)
    if not (out/"selected.json").exists():
        train=[tensors(a) for a in training(cohort.prior,tail,source,records)]
        dev=[tensors(cohort.case(i,"dev")) for i in range(100)]
        fit(out,lock,device,net,train,dev)
        del train,dev
    sel=read_json(out/"selected.json")
    if sel["signature"]!=digest(lock) or sel["sha"]!=sha256(out/sel["file"]):raise ValueError("selection")
    net.load_state_dict(load(out/sel["file"]))
    net.eval()
    bank=TestBank(out,data)
    for part,count in (("val",400),("test",500)):
        rows=[]
        for i in range(count):
            path=out/part/f"{i:03}.json"
            sig=digest([sel,part,bank.idx[i] if part=="test" else cohort.idx["eval"][i]])
            if not path.exists():
                if part=="val":
                    a=cohort.case(i)
                    cold,_=cohort.cold(i,a)
                else:a,cold=bank.case(i)
                pred,dt=infer(net,a,device)
                x,m=a["label"],a["mask"]
                row=dict(case=i,mask=raw(m),**evaluate(x,pred,m,cold["prediction"][...,0]),
                    **regions(x,pred,m),first_ms=dt[0],first_warm_ms=dt[1],
                    steady_ms=dt[2:].mean(),p95_ms=np.percentile(dt[2:],95),warm_s=dt[1:].sum()/1000)
                atomic_json(path,dict(sig=sig,row=row))
            record=read_json(path)
            if record["sig"]!=sig:raise ValueError("resume")
            rows.append(record["row"])
            if i<2 or (i+1)%25==0:print("MULTI",part,i+1,flush=True)
        if part=="val":
            if sum(r["frames"] for r in rows)!=67996:raise ValueError("val coverage")
            table(out/"val.csv",rows)
    atomic_json(out/"run.json",dict(wall_s=perf_counter()-t0,source=bank.run["index"],
                peak_bytes=torch.cuda.max_memory_allocated(),timing="resident readout only"))
    finish(out,rows,["curve.csv","dev100.csv","selected.json","val.csv"])


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
