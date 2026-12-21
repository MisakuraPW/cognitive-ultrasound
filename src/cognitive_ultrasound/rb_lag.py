"""Optional one-frame lookahead for frozen BFmem, never a transition of acquisition."""
from pathlib import Path
from time import perf_counter as clock
import sys,csv
import torch
from torch import nn
import numpy as np
from .rb_testbank import (models,frozen,evaluate,finish,history,Reader,stream,timing,raw,
    configure,load,environment,READER,atomic_json,read_json,digest,sha256,bind,table,PREFIX)
from .rb_test import TestBank,JOB
from .rb_memory import training,checked,TAIL,schedule,save,snapshot,restore,tick,data_for
from .rb_train import mini
from .rb_model import project,ld,merge,Block
from .rb_cohort import Cohort,SEAL

SEED=811
LIMIT=72


class Lag(nn.Module):
    def __init__(self,lag=1):
        super().__init__()
        if lag not in (0,1):raise ValueError("wait")
        self.lag=lag
        self.body=nn.Sequential(nn.Conv2d(26,32,3,padding=1),nn.SiLU(),
            *(Block(32,d) for d in (1,2,4,2,1)),nn.Conv2d(32,2,3,padding=1))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self,h,img,a,b):
        # a = target t, b = sole next measurement update. h belongs to t.
        mask=a["mask"][:,None].expand_as(a["mu"])
        nxt=b["mask"][:,None].expand_as(a["mu"])
        delta=ld(b["obs"]-img*b["mask"][:,None])
        info=torch.stack((a["mu"],a["z"].std(1,unbiased=False),mask,nxt,b["innov"],b["dm"]),1)
        return project(img+merge(self.body(torch.cat([h,ld(img),delta,info],1))),a)


def batch(reader,head,a):
    # Memory starts empty at the beginning of a training clip; never reset at evaluation.
    b,t=a["w"].shape[:2]
    flat={k:v.flatten(0,1) for k,v in a.items() if k!="label"}
    with torch.no_grad():
        c=reader.condition(flat).reshape(b,t,-1,56,112)
        state=None
        yy,states=[],[]
        for u in c.unbind(1):
            y,state=reader(u,state=state)
            yy.append(y)
            states.append(state)
        img=project(torch.stack(yy,1).flatten(0,1),flat).reshape(b,t,112,112)
    target={k:v[:,:-1].flatten(0,1) for k,v in a.items() if k!="label"}
    future=({k:v[:,1:].flatten(0,1) for k,v in a.items() if k!="label"} if head.lag else target)
    u=head(torch.stack(states[:-1],1).flatten(0,1),img[:,:-1].flatten(0,1),target,future)
    return u.reshape(b,t-1,112,112),img


class Observer:
    """After processing time t emit the refinement for t-1. Only one record is retained."""
    def __init__(self,head):
        self.head=head
        self.prev=None
        self.results=[]
        self.cost=[]

    def __call__(self,one,img,state):
        frame={k:v[:,0] for k,v in one.items()}
        current=img[:,0]
        if not self.head.lag:
            if self.prev is None:self.results.append(current)
            else:
                start=tick(img.device)
                self.results.append(self.head(state,current,frame,frame))
                self.cost.append(tick(img.device)-start)
        elif self.prev is not None and not self.results:
            self.results.append(self.prev[1])
        elif self.prev is not None:
            start=tick(img.device)
            self.results.append(self.head(*self.prev,frame))
            self.cost.append(tick(img.device)-start)
        self.prev=state,current,frame

    def output(self):
        # Frame zero always retains its original readout; last has no lookahead.
        # Instant computes the final frame too, but the predeclared common endpoint
        # is the original BFmem output for both arms.
        y=self.results if self.head.lag else self.results[:-1]
        return torch.cat([*y,self.prev[1]]).cpu().numpy()


@torch.no_grad()
def validate(reader,head,dev,device):
    head.eval()
    scores=[]
    for frames in dev:
        a={k:v[None].to(device) for k,v in frames.items() if k!="label"}
        pred,_=batch(reader,head,a)
        err=pred[0,1:].cpu()-frames["label"][1:-1]
        scores.append(float((10*torch.log10(4/err.square().mean((1,2)).clamp_min(1e-12))).mean()))
    if len(scores)!=100 or not np.isfinite(scores).all():raise ValueError("validation")
    return scores


def fit(out,lock,device,reader,head,raw,dev):
    sig=digest(lock)
    p=out/"state.pt"
    opt=torch.optim.AdamW(head.parameters(),lr=2e-4,weight_decay=.0001)
    st=restore(p,head,opt,sig) if p.exists() else dict(signature=sig,curve=[],scores=[],best=-1.e9,bad=0)
    lengths=[len(a["z"]) for a in raw]
    for epoch in range(len(st["curve"])+1,LIMIT+1):
        if st["bad"]>=8:break
        head.train()
        t=tick(device)
        plan=schedule(lengths,epoch,SEED)
        losses=[]
        for j in range(0,len(plan),4):
            cache,locations=[],[]
            for ix,(k,start) in enumerate(plan[j:j+4]):
                left=max(0,start-2)
                cache.append(data_for({name:v[left:start+8] for name,v in raw[k].items()}))
                locations.append((ix,start-left))
            a=mini(cache,locations,device)
            pred,_=batch(reader,head,a)
            loss=(pred-a["label"][:,:-1]).square().mean()*112/98
            if not torch.isfinite(loss):raise FloatingPointError("lag loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach().item())
        cost=tick(device)-t
        scores=validate(reader,head,dev,device)
        val=float(np.mean(scores))
        st["bad"]=0 if val>st["best"]+.01 else st["bad"]+1
        if val>st["best"]:
            st.update(epoch=epoch,best=val)
            save(out/f"best-{epoch}.pt",head.state_dict())
        st["scores"].append(scores)
        st["curve"].append(dict(epoch=epoch,train_s=cost,loss=np.mean(losses),dev=val,plan=digest(plan)))
        snapshot(p,head,opt,st)
        print("LAG_DEV",epoch,val,st["bad"],flush=True)
    table(out/"curve.csv",st["curve"])
    table(out/"dev100.csv",[dict(case=i,epoch=e,psnr=x) for e,s in enumerate(st["scores"],1) for i,x in enumerate(s)])
    name=f"best-{st['epoch']}.pt"
    atomic_json(out/"selected.json",dict(signature=sig,epoch=st["epoch"],best=st["best"],file=name,
        sha=sha256(out/name),stop="patience" if st["bad"]>=8 else "budget",updates=len(st["curve"])*512))


def main(out,data,lag):
    t0=clock()
    device=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("card")
    atomic_json(out/"device.json",environment(device))
    torch.manual_seed(SEED)
    reader=Reader("bfmem").to(device)
    weights,_=frozen(out,"bfmem",811,2017792,READER)
    reader.load_state_dict(load(weights))
    reader.eval().requires_grad_(False)
    head=Lag(lag).to(device)
    cohort=Cohort(out,data)
    tail=out.parent/f"{PREFIX}tail-{TAIL}"
    source,records,receipt=checked(tail)
    if source["seal"]!=cohort.meta["seal"] or source["cap"]!=64 or len(records)!=1024:raise ValueError("train")
    lock=dict(revision=(out/"revision.txt").read_text().strip(),seed=SEED,reader=READER,lag=lag,
        clips=2,length=8,targets=7,batch=4,patience=8,delta=.01,epochs=LIMIT,first=1,
        dev="mean PSNR t=1..n-2, dev100",cohort=SEAL,tail=receipt,test=JOB)
    bind(out,lock)
    if not (out/"selected.json").exists():
        train=training(cohort.prior,tail,source,records)
        dev=[data_for(cohort.case(i,"dev")) for i in range(100)]
        fit(out,lock,device,reader,head,train,dev)
        del train,dev
    sel=read_json(out/"selected.json")
    if sel["signature"]!=digest(lock) or sel["sha"]!=sha256(out/sel["file"]):raise ValueError("selection")
    head.load_state_dict(load(out/sel["file"]))
    head.eval()
    bank=TestBank(out,data)
    net,score=models(out,cohort.base,device)
    with (bank.p/"cases.csv").open(encoding="utf-8-sig") as f:
        reference=list(csv.DictReader(f))
    rows=[]
    for i,n in enumerate(bank.names):
        p=out/"cases"/f"{i:03}.json"
        sig=digest([sel,bank.idx[i]])
        if not p.exists():
            a,cold=bank.case(i)
            init=[torch.as_tensor(v[None],device=device) for v in (
                cold["resume_posterior_samples"][...,-1],cold["mask"],cold["measurement"][...,0])]
            observer=Observer(head)
            y,m,z,t,prep,wall=stream(net,score,reader,torch.as_tensor(a["label"],device=device),init,n,observer)
            np.testing.assert_array_equal(a["mask"],m)
            np.testing.assert_array_equal(a["z"],z)
            first=cold["prediction"][...,0]
            base=evaluate(a["label"],y,m,first)
            if int(reference[i]["case"])!=i or abs(base["all_psnr"]-float(reference[i]["all_psnr"]))>1e-5:
                raise ValueError("instant readout drift")
            delayed=observer.output()
            np.testing.assert_array_equal(delayed[0],y[0])
            np.testing.assert_array_equal(delayed[-1],y[-1])
            row=dict(case=i,**evaluate(a["label"],delayed,m,first),**timing(t,prep,wall),
                     correction_ms=1000*np.mean(observer.cost),immediate=base["all_psnr"],
                     wait_frames=lag,mask=bank.idx[i]["mask"])
            atomic_json(p,dict(sig=sig,row=row))
        r=read_json(p)
        if r["sig"]!=sig:raise ValueError("resume")
        rows.append(r["row"])
        if i<2 or (i+1)%25==0:print("LAG_EVAL",i+1,flush=True)
    atomic_json(out/"run.json",dict(wall_s=clock()-t0,source=bank.run["index"]))
    finish(out,rows,["curve.csv","dev100.csv","selected.json"])


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
