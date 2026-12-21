"""Causal action comparisons with the same frozen F0, measurement noise stream and BFmem."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import torch
from .rb_testbank import (models,frozen,evaluate,configure,load,environment,Reader,
    atomic_json,read_json,digest,sha256,bind,table,report_bundle,READER,WEIGHT,SHA,raw)
from .rb_test import TestBank,JOB
from .rb_cohort import Cohort,SEAL
from .rb_live import input_step,sequence,generator,tick,process_noise,packed,reveal,timing

BASE=("score","f0","fixed","cycle","jump","reverse","random")


def periodic(rule,t,device):
    phase={"fixed":0,"cycle":t-1,"jump":3*(t-1),"reverse":(0,4,2,6,1,5,3,7)[(t-1)%8]}[rule]%8
    return (torch.arange(112,device=device)%8==phase)[None]


def decide(rule,net,head,z,age,past,t,random,policy=None):
    if rule=="score":return head.plan(net,z)[0],None
    if rule=="f0":return net.action(packed(net,z)),None
    if rule=="random":
        ix=torch.randperm(112,generator=random,device=z.device)[:14]
        return torch.zeros_like(age,dtype=torch.bool).scatter(1,ix[None],True),None
    if policy is not None:return policy.decide(net,head,z,age,past,t)
    return periodic(rule,t,z.device),None


def start(a,name,device):
    z,m,y=[torch.as_tensor(a[k][:1],device=device) for k in ("z","mask","y")]
    rng=generator(device,name,"online")
    torch.randn(1,2,56,112,device=device,generator=rng)
    return z,m.bool(),y,rng


def depth_grid(device):
    return torch.as_tensor(np.linspace(-1,1,56,dtype="f"),device=device)[None,:,None].expand(1,56,112)


@torch.no_grad()
def run(nets,a,name,rule,device,policy=None,check=False):
    net,head,reader=nets
    x=torch.as_tensor(a["label"],device=device)
    depth=depth_grid(device)
    random=generator(device,name,"random-set")
    z,m,y,rng=start(a,name,device)
    history,prev,state=[],None,None
    masks,images,dt,choices=[],[],[],[]
    age=torch.full_like(m,32,dtype=torch.float)
    past=[]
    begin=tick(device)
    for t in range(len(x)):
        now=tick(device)
        if t:
            m,index=decide(rule,net,head,z,age,past,t,random,policy)
            if index is not None:choices.append(index)
        host=m.cpu()
        ready=tick(device)
        if t:
            y=reveal(x[t:t+1],m)
            z=head.assimilate(net,z,y,m,process_noise(net,packed(net,z),rng),None)
        age=torch.where(m,0.,(age+1).clamp_max(32))
        past=(past+[m])[-3:]
        updated=tick(device)
        one,history,prev=input_step(history,prev,z,y,m,depth)
        img,state=sequence(reader,one,state)
        end=tick(device)
        dt.append((ready-now,updated-ready,end-updated,end-now))
        masks.append(host[0])
        images.append(img[0,0])
        if check:np.testing.assert_array_equal(z[0].cpu().numpy(),a["z"][t])
    wall=tick(device)-begin
    mask=torch.stack(masks).numpy()
    if not np.all(mask.sum(1)==14):raise ValueError("line count")
    if check:np.testing.assert_array_equal(mask,a["mask"])
    hist={} if not choices else {f"fraction{k}":float(v) for k,v in enumerate(
            torch.bincount(torch.cat(choices),minlength=policy.count).cpu().numpy()/len(choices))}
    return torch.stack(images).cpu().numpy(),mask,dict(**timing(np.array(dt),0.,wall),**hist)


@torch.no_grad()
def replay(reader,a,device):
    # Reuse verified F0/score states, never simulate a second acquisition for the reference.
    z,m,y=[torch.as_tensor(a[k],device=device) for k in ("z","mask","y")]
    history,prev,h=[],None,None
    images=[]
    grid=depth_grid(device)
    for t in range(len(y)):
        one,history,prev=input_step(history,prev,z[t:t+1],y[t:t+1],m[t:t+1],grid)
        img,h=sequence(reader,one,h)
        images.append(img[0,0])
    return torch.stack(images).cpu().numpy()


def coverage(m):
    # Initial age is unknown before the cold frame, use elapsed time as a lower bound.
    t=np.arange(len(m))[:,None]
    age=t-np.maximum.accumulate(np.where(m,t,-1),axis=0)
    idx=np.nonzero(m[1:])[1].reshape(-1,14)
    gaps=np.diff(np.pad(idx,((0,0),(1,1)),constant_values=(-1,112)),axis=1)-1
    w=np.lib.stride_tricks.sliding_window_view(m[1:],3,axis=0).any(-1)
    blind=~(w|np.pad(w[:,1:],((0,0),(0,1)))|np.pad(w[:,:-1],((0,0),(1,0))))
    return dict(age_mean=age[1:].mean(),age_max=int(age.max()),gap=gaps.max(1).mean(),
                blind3=blind.mean(),cover3=w.sum(1).mean(),repeat=(m[:-1]&m[1:]).sum(1).mean())


def compare(pred,m,ref,a):
    same=~(a["mask"][1:]|m[1:])
    x=a["label"][1:]
    return dict(common_free_mae=np.abs(pred[1:]-x).mean(1)[same].mean(),
                score_free_mae=np.abs(ref[1:]-x).mean(1)[same].mean(),
                overlap=(m[1:]&a["mask"][1:]).sum(1).mean(),**coverage(m))


def setup(out,data,task):
    device=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("card")
    atomic_json(out/"device.json",environment(device))
    cohort=Cohort(out,data)
    net,head=models(out,cohort.base,device)
    weights,_=frozen(out,"bfmem",811,2017792,READER)
    reader=Reader("bfmem").to(device)
    reader.load_state_dict(load(weights))
    reader.eval().requires_grad_(False)
    lock=dict(revision=(out/"revision.txt").read_text().strip(),reader=READER,score=SHA,f0=WEIGHT,
              task=task,cohort=SEAL,test=JOB,seed="online",timing="resident post-cold serial",
              control="BFmem frozen on score acquisition",rules=BASE)
    return device,cohort,(net,head,reader),lock


def assess(out,data,device,cohort,nets,lock,policy=None,extras=()):
    begin=perf_counter()
    bank=TestBank(out,data)
    methods=BASE if policy is None else (lock["task"],)
    for split,size,total in (("val",400,67996),("test",500,88167)):
        rows=[]
        for i in range(size):
            key=cohort.idx["eval"][i] if split=="val" else bank.idx[i]
            path=out/split/f"{i:03}.json"
            sig=digest([lock,split,i,key])
            if not path.exists():
                if split=="val":
                    a=cohort.case(i)
                    cold,_=cohort.cold(i,a)
                    name=cohort.names["eval"][i]
                else:
                    a,cold=bank.case(i)
                    name=bank.names[i]
                ref=replay(nets[-1],a,device)
                stats=[]
                for rule in methods:
                    if rule=="score" and i>=3:
                        pred,m,t=ref,a["mask"],{k:None for k in timing(np.zeros((4,4)),0.,0.)}
                    else:
                        pred,m,t=run(nets,a,name,rule,device,policy,rule=="score")
                        if rule=="score":np.testing.assert_array_equal(pred,ref)
                    stats.append(dict(case=i,rule=rule,mask=raw(m),score_mask=raw(a["mask"]),
                          **evaluate(a["label"],pred,m,cold["prediction"][...,0]),
                          **compare(pred,m,ref,a),**t))
                atomic_json(path,dict(sig=sig,rows=stats))
            rec=read_json(path)
            if rec["sig"]!=sig:raise ValueError("resume")
            rows.extend(rec["rows"])
            if i<3 or (i+1)%10==0:print("ACTION",split,i+1,round(perf_counter()-begin,1),flush=True)
        for rule in methods:
            part=[r for r in rows if r["rule"]==rule]
            if len(part)!=size or sum(r["frames"] for r in part)!=total:raise ValueError("coverage")
        table(out/f"{split}.csv",rows)
    atomic_json(out/"run.json",dict(evaluation_s=perf_counter()-begin,source=bank.run["index"]))
    report_bundle(out,["model_run.json","device.json","val.csv","test.csv","run.json",*extras])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("CHOICE_OK",methods,flush=True)


def main(out,data):
    device,cohort,nets,lock=setup(out,data,"base")
    bind(out,lock)
    assess(out,data,device,cohort,nets,lock)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
