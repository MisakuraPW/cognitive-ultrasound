"""Cached exact recurrent prefixes, sliding one-frame correction and locked testing."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from .rb_feedback import Feedback
from .rb_testbank import (Reader,frozen,configure,load,environment,READER,atomic_json,bind,
    read_json,digest,sha256,table,finish,evaluate,raw,PREFIX)
from .rb_cohort import Cohort,SEAL
from .rb_test import TestBank,JOB,LOCKED
from .rb_memory import training,checked,TAIL,schedule,save,snapshot,restore,tick,data_for
from .rb_model import project

SEED=811
LIMIT=72
KEYS=("pred","h","y","mask","z","label")


@torch.no_grad()
def prefix(reader,a,device):
    # Entire causal prefix, including the true first observed frame.
    feat=data_for(a)
    state=None
    images=[]
    hidden=[]
    for left in range(0,len(a["z"]),16):
        f={k:v[left:left+16].to(device) for k,v in feat.items() if k!="label"}
        im=[]
        for u in reader.condition(f).split(1):
            y,state=reader(u,state=state)
            im.append(y)
            hidden.append(state)
        images.append(project(torch.cat(im),f))
    return dict(pred=torch.cat(images),h=torch.cat(hidden),
                **{k:torch.as_tensor(a[k]) for k in KEYS[2:]})


def inputs(batch):
    p,h,y,m,z,x=[batch[k] for k in KEYS]
    return (p[:-1],h[:-1],h[1:],y[:-1],m[:-1],y[1:],m[1:],z[:-1],z[1:]),x[:-1]


def mini(cache,plan,device):
    # Each pair formed before concatenation, never pair frames across videos.
    pairs=[inputs({k:v[s:s+8] for k,v in cache[i].items()}) for i,s in plan]
    return [torch.cat(col).to(device) for col in zip(*(u for u,_ in pairs))],torch.cat([t for _,t in pairs]).to(device)


@torch.no_grad()
def correct(head,a,device,timed):
    # Emit original first and last frame. Correct t only after receipt of t+1.
    q,_=inputs({k:v[1:].to(device) for k,v in a.items()})
    first=a["pred"][:1]
    rows=[first]
    dt=[]
    for args in zip(*(v.split(1 if timed else 32) for v in q)):
        if timed:start=tick(device)
        rows.append(head(*args))
        if timed:dt.append(tick(device)-start)
    rows.append(a["pred"][-1:])
    return torch.cat(rows),np.asarray(dt)*1000


@torch.no_grad()
def validate(head,dev,device):
    head.eval()
    vals=[]
    for a in dev:
        y,_=correct(head,a,device,False)
        e=y[1:-1]-a["label"][1:-1].to(device)
        vals.append(float((10*torch.log10(4/e.square().mean((1,2)).clamp_min(1e-12))).mean()))
    if not np.isfinite(vals).all() or len(vals)!=100:raise ValueError("dev")
    return vals


def fit(out,head,lock,reader,group,device,tail,source,records):
    p=out/"state.pt"
    sig=digest(lock)
    opt=torch.optim.AdamW(head.parameters(),lr=2.e-4,weight_decay=.0001)
    st=restore(p,head,opt,sig) if p.exists() else dict(signature=sig,curve=[],scores=[],best=-1.e9,bad=0)
    # Only h and the immediate output persist on GPU. 1124 x <=64 FP32 histories <31 GiB.
    source_data=training(group.prior,tail,source,records)
    train=[]
    for i,a in enumerate(source_data):
        train.append(prefix(reader,a,device))
        if (i+1)%128==0:print("PREFIX",i+1,torch.cuda.memory_allocated(),flush=True)
    del source_data
    dev=[prefix(reader,group.case(i,"dev"),device) for i in range(100)]
    lengths=[len(a["mask"]) for a in train]
    for epoch in range(len(st["curve"])+1,LIMIT+1):
        if st["bad"]>=8:break
        head.train()
        t=tick(device)
        plan=schedule(lengths,epoch,SEED)
        losses=[]
        for j in range(0,len(plan),4):
            u,x=mini(train,plan[j:j+4],device)
            opt.zero_grad(set_to_none=True)
            loss=(head(*u)-x).square().mean()*112/98
            if not torch.isfinite(loss):raise FloatingPointError("correction")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach().item())
        s=tick(device)
        scores=validate(head,dev,device)
        val=float(np.mean(scores))
        st["bad"]=0 if val>st["best"]+.01 else st["bad"]+1
        if val>st["best"]:
            st.update(epoch=epoch,best=val)
            save(out/f"best-{epoch}.pt",head.state_dict())
        st["scores"].append(scores)
        st["curve"].append(dict(epoch=epoch,dev=val,train_s=s-t,dev_s=tick(device)-s,loss=np.mean(losses),plan=digest(plan)))
        snapshot(p,head,opt,st)
        print("FEEDBACK_DEV",epoch,val,st["bad"],flush=True)
    table(out/"curve.csv",st["curve"])
    table(out/"dev100.csv",[dict(case=i,epoch=e,psnr=x) for e,r in enumerate(st["scores"],1) for i,x in enumerate(r)])
    name=f"best-{st['epoch']}.pt"
    atomic_json(out/"selected.json",dict(signature=sig,epoch=st["epoch"],best=st["best"],file=name,
        sha=sha256(out/name),stop="patience" if st["bad"]>=8 else "budget",updates=len(st["curve"])*512))


def distance(x,m,base,pred):
    # Warm targets 1 .. n-2, excluding already measured target columns.
    ix=np.where(m[2:])[1].reshape(-1,14)
    d=np.abs(ix[:,:,None]-np.arange(112)).min(1)
    rows={}
    for name,cond in (("0",d==0),("1",d==1),("2",d==2),("34",(d==3)|(d==4)),("5",d>=5)):
        ok=cond&~m[1:-1]
        rows["n"+name]=int(ok.sum()*112)
        for k,y in (("before",base),("after",pred)):
            rows[k+name]=float(np.abs(y[1:-1]-x[1:-1]).sum(1,dtype=np.float64)[ok].sum())
    if sum(rows["n"+s] for s in ("0","1","2","34","5"))!=98*112*(len(x)-2):
        raise ValueError("distance partition")
    return rows


def main(out,data,mode):
    start=perf_counter()
    device=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("card")
    atomic_json(out/"device.json",environment(device))
    group=Cohort(out,data)
    tail=out.parent/f"{PREFIX}tail-{TAIL}"
    source,records,receipt=checked(tail)
    if source["seal"]!=group.meta["seal"] or source["cap"]!=64 or len(records)!=1024:raise ValueError("train")
    arm="bwmem" if mode=="w" else "bfmem"
    job,sha=LOCKED[arm,811] if mode=="w" else (2017792,READER)
    path,_=frozen(out,arm,811,job,sha)
    reader=Reader(arm).to(device)
    reader.load_state_dict(load(path))
    reader.eval().requires_grad_(False)
    torch.manual_seed(SEED)
    head=Feedback(mode).to(device)
    lock=dict(revision=(out/"revision.txt").read_text().strip(),arm=arm,mode=mode,seed=SEED,
        reader=sha,job=job,cohort=SEAL,tail=receipt,test=JOB,epochs=LIMIT,patience=8,delta=.01,
        params=sum(p.numel() for p in head.parameters()),dev="100 warm 1..n-2",wait=1,
        init="frozen entire prefixes",timing="resident correction only")
    bind(out,lock)
    if not (out/"selected.json").exists():
        fit(out,head,lock,reader,group,device,tail,source,records)
        torch.cuda.empty_cache()
    sel=read_json(out/"selected.json")
    if sel["signature"]!=digest(lock) or sel["sha"]!=sha256(out/sel["file"]):raise ValueError("selected")
    head.load_state_dict(load(out/sel["file"]))
    head.eval()
    bank=TestBank(out,data)
    for part,count in (("val",400),("test",500)):
        rows=[]
        for i in range(count):
            path=out/part/f"{i:03}.json"
            sig=digest([sel,part,i,bank.run["index"]])
            if not path.exists():
                if part=="val":
                    a=group.case(i)
                    cold,_=group.cold(i,a)
                else:a,cold=bank.case(i)
                b=prefix(reader,a,device)
                y,dt=correct(head,b,device,True)
                base=b["pred"].cpu().numpy()
                pred=y.cpu().numpy()
                x,m=a["label"],a["mask"]
                np.testing.assert_array_equal(base[[0,-1]],pred[[0,-1]])
                first=cold["prediction"][...,0]
                before=evaluate(x,base,m,first)
                row=dict(case=i,mask=raw(m),**evaluate(x,pred,m,first),**distance(x,m,base,pred),
                         correction_ms=dt.mean(),p95_ms=np.quantile(dt,.95),wait=1,
                         **{"instant_"+k:v for k,v in before.items() if k.startswith(("lag1_","common_","tail_","all_"))})
                atomic_json(path,dict(sig=sig,row=row))
            value=read_json(path)
            if value["sig"]!=sig:raise ValueError("resume")
            rows.append(value["row"])
            if i<2 or (i+1)%25==0:print("FEEDBACK",part,i+1,flush=True)
        if part=="val":
            if sum(r["frames"] for r in rows)!=67996:raise ValueError("val")
            table(out/"val.csv",rows)
    atomic_json(out/"run.json",dict(wall_s=perf_counter()-start,source=bank.run["index"],
                peak_bytes=torch.cuda.max_memory_allocated()))
    finish(out,rows,["curve.csv","dev100.csv","selected.json","val.csv"])


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
