"""Compare learned ranking with and without FM features. Inputs stop before the target."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from .rb_actions import proposals,SETS,CHANNELS
from .rb_choose import (setup,assess,run,bind,digest,atomic_json,read_json,sha256,table)
from .rb_memory import restore,snapshot,save
from .rb_testbank import PREFIX,load

SEED=811
LIMIT=10


class Rank(nn.Module):
    count=len(SETS)
    def __init__(self,arm):
        super().__init__()
        if arm not in ("geom","belief"):raise ValueError("rank")
        self.arm=arm
        self.body=nn.Sequential(nn.Conv1d(CHANNELS+1,32,5,padding=2),nn.SiLU(),
            nn.Conv1d(32,32,5,padding=4,dilation=2),nn.SiLU(),
            nn.Conv1d(32,24,5,padding=8,dilation=4),nn.SiLU())
        self.read=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,f,masks):
        if self.arm=="geom":f=torch.cat([f[:,:5],torch.zeros_like(f[:,5:])],1)
        b,k,l=masks.shape
        m=masks.reshape(-1,1,l)
        v=self.body(torch.cat([f.repeat_interleave(k,0),m],1))
        y=self.read(torch.cat([v.mean(-1),(v*m).sum(-1)/14],1)).view(b,k)
        return y-y[:,:1]

    def decide(self,net,head,z,age,past,t):
        f,m=proposals(net,head,z,age,past,t)
        ix=self(f,m).argmax(1)
        return m.gather(1,ix[:,None,None].expand(-1,1,112))[:,0],ix


def dataset(path,index,part,sig):
    batch=[]
    for i,row in enumerate(index[part]):
        p=path/part/f"{i:04}.npz"
        if row["source"]!=digest([sig,part,i]) or row["sha256"]!=sha256(p):raise ValueError("labels")
        with np.load(p,allow_pickle=False) as f:
            batch.append([torch.as_tensor(f[k]) for k in ("features","masks","gain")])
    return tuple(torch.cat(a) for a in zip(*batch))


@torch.no_grad()
def check(out,model,labels,device):
    model.eval()
    f,m,v=labels
    y=torch.cat([model(x.to(device),a.to(device)).cpu() for x,a in zip(f.split(64),m.split(64))])
    rows=[]
    for i,(a,q) in enumerate(zip(y.numpy(),v.numpy())):
        rows.append(dict(frame=i,choice=a.argmax(),best=q.argmax(),gain=q[a.argmax()],
            upper=q.max(),mae=abs(a-q).mean(),**{f"pred{k}":p for k,p in enumerate(a)},
            **{f"true{k}":p for k,p in enumerate(q)}))
    table(out/"diagnostic.csv",rows)


def fit(out,nets,device,model,lock,train,dev,cohort):
    p=out/"state.pt"
    sig=digest(lock)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    st=restore(p,model,opt,sig) if p.exists() else dict(signature=sig,curve=[],scores=[],best=-1.e9,bad=0)
    for e in range(len(st["curve"])+1,LIMIT+1):
        if st["bad"]>=4:break
        plan=torch.randperm(len(train[0]),generator=torch.Generator().manual_seed(SEED+e))
        model.train()
        losses=[]
        for j in plan.split(64):
            f,m,v=[a[j].to(device) for a in train]
            d=model(f,m)-v
            loss=(d.square().mean()+.5*(d-d.mean(1,keepdim=True)).square().mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        model.eval()
        vals=[]
        for i,a in enumerate(dev):
            y,_,_=run(nets,a,cohort.names["dev"][i],lock["task"],device,model)
            mse=np.square(y[1:]-a["label"][1:]).mean((1,2))
            vals.append(float((10*np.log10(4/mse.clip(min=1e-12))).mean()))
        if len(vals)!=100 or not np.isfinite(vals).all():raise ValueError("autonomous dev")
        v=float(np.mean(vals))
        st["bad"]=0 if v>st["best"]+.005 else st["bad"]+1
        if v>st["best"]:
            st.update(epoch=e,best=v)
            save(out/f"best-{e}.pt",model.state_dict())
        st["curve"].append(dict(epoch=e,dev=v,loss=np.mean(losses)))
        st["scores"].append(vals)
        snapshot(p,model,opt,st)
        print("RANK_DEV",e,v,flush=True)
    table(out/"curve.csv",st["curve"])
    table(out/"dev100.csv",[dict(case=i,epoch=e,psnr=x) for e,s in enumerate(st["scores"],1) for i,x in enumerate(s)])
    name=f"best-{st['epoch']}.pt"
    atomic_json(out/"selected.json",dict(signature=sig,epoch=st["epoch"],best=st["best"],file=name,
            sha=sha256(out/name),stop="patience" if st["bad"]>=4 else "budget"))


def main(out,data,arm,job):
    device,cohort,nets,lock=setup(out,data,arm)
    p=out.parent/f"{PREFIX}choose-labels-{job}"
    info=read_json(p/"model_run.json")
    index=read_json(p/"index.json")
    seal=read_json(p/"complete.json")
    if (seal!=dict(lock=digest(info),index=digest(index)) or info["sets"]!=list(SETS)
         or any(info[k]!=lock[k] for k in ("f0","reader","score","cohort"))
         or len(index["train"])!=1024 or len(index["dev"])!=32):raise ValueError("label bank")
    torch.manual_seed(SEED)
    model=Rank(arm).to(device)
    lock.update(label_job=job,labels=seal,sets=SETS,seed_training=SEED,epochs=LIMIT,dev="autonomous PSNR 100 warm",
                params=sum(p.numel() for p in model.parameters()),patience=4,delta=.005)
    bind(out,lock)
    if not (out/"selected.json").exists():
        train=dataset(p,index,"train",seal["lock"])
        dev=[cohort.case(i,"dev") for i in range(100)]
        fit(out,nets,device,model,lock,train,dev,cohort)
        del train,dev
    sel=read_json(out/"selected.json")
    if sel["signature"]!=digest(lock) or sel["sha"]!=sha256(out/sel["file"]):raise ValueError("checkpoint")
    model.load_state_dict(load(out/sel["file"]))
    model.eval()
    check(out,model,dataset(p,index,"dev",seal["lock"]),device)
    assess(out,data,device,cohort,nets,dict(lock,selection=sel),model,
           ("curve.csv","selected.json","dev100.csv","diagnostic.csv"))


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
