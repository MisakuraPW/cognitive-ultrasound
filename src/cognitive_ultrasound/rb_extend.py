"""A continuation from the actual 72-epoch optimizer, never selecting on test."""
from pathlib import Path
import sys
import numpy as np
import torch
from .rb_memory import (Reader,configure,generator,tick,data_for,schedule,train_plan,snapshot,restore,
    load,save,infer,table,environment,optimizer,verify_updates,evaluate_dev,training,TAIL,checked)
from .rb_cohort import Cohort,SEAL,READER,report_bundle
from .rb_testbank import frozen,PREFIX,sha256,digest,read_json,atomic_json,bind,raw,evaluate,finish
from .rb_test import TestBank,JOB,LOCKED,PLANS
from .rb_multi_run import regions

LIMIT=192
PARENTS={**LOCKED,("bfmem",811):(2017792,READER)}


def rate(e):
    if not 73<=e<=LIMIT:raise ValueError(e)
    return float(.00001+.000095*(1+np.cos(np.pi*(e-73)/(LIMIT-73))))


def update(st,v,epoch):
    if v>st["anchor"]+.005:st.update(anchor=v,bad=0)
    else:st["bad"]+=1
    if v>st["best"]:
        st.update(best=v,epoch=epoch)
        return True
    return False


def fit(out,lock,parent,sel,net,device,train,dev):
    seed=lock["seed"]
    sizes=[len(a["z"]) for a in train]
    plans=[digest(schedule(sizes,e,seed)) for e in range(1,LIMIT+1)]
    if digest(plans[:72])!=PLANS[seed] or sel["plans"]!=PLANS[seed]:raise ValueError("old schedule")
    p=out/"state.pt"
    sig=digest(lock)
    opt=optimizer(net)
    if p.exists():
        st=restore(p,net,opt,sig)
        if st["plans"]!=digest(plans):raise ValueError("schedule")
    else:
        # Always retain the old best checkpoint. Selection still uses the original dev100.
        net.load_state_dict(load(parent/sel["file"]))
        save(out/"inherited.pt",net.state_dict())
        st=dict(signature=sig,curve=[],scores=[],epoch=sel["epoch"],best=sel["best"],
                anchor=sel["best"],bad=0,plans=digest(plans),file="inherited.pt")
        if lock["state_sha"]:
            q=load(parent/"state.pt")
            info=q["stats"]
            if (info["done"]!=72 or info["signature"]!=sel["signature"] or info["plans"]!=sel["plans"]
               or info["epoch"]!=sel["epoch"] or info["best"]!=sel["best"]
               or [c["plan"] for c in info["curve"]]!=plans[:72]):raise ValueError("parent state")
            verify_updates(net,q["optimizer"],72*512)
            net.load_state_dict(q["weights"])
            opt.load_state_dict(q["optimizer"])
            st["start"]=72
        else:st["start"]=sel["epoch"]
        print("EXTEND",st["start"],"optimizer",bool(lock["state_sha"]),flush=True)
    while st["bad"]<16 and st["start"]+len(st["curve"])<LIMIT:
        epoch=st["start"]+len(st["curve"])+1
        for g in opt.param_groups:g["lr"]=rate(max(73,epoch))
        start=tick(device)
        net.train()
        losses=train_plan(net,opt,train,device,schedule(sizes,epoch,seed),generator(device,"update",seed,epoch),epoch)
        if len(losses)!=512:raise ValueError("update budget")
        t=tick(device)
        scores=evaluate_dev(net,dev,device)
        val=float(np.mean(scores))
        if update(st,val,epoch):
            st["file"]=f"best-{epoch}.pt"
            save(out/st["file"],net.state_dict())
        st["curve"].append(dict(epoch=epoch,lr=opt.param_groups[0]["lr"],dev=val,loss=np.mean(losses),
            bad=st["bad"],plan=plans[epoch-1],train_s=t-start,dev_s=tick(device)-t))
        st["scores"].append(scores)
        snapshot(p,net,opt,st)
        print("EXTEND_DEV",epoch,val,st["bad"],flush=True)
    table(out/"curve.csv",st["curve"])
    table(out/"dev100.csv",[dict(case=i,epoch=e,psnr=v)
        for e,r in enumerate(st["scores"],st["start"]+1) for i,v in enumerate(r)])
    atomic_json(out/"selected.json",dict(signature=sig,epoch=st["epoch"],best=st["best"],start=st["start"],
        file=st["file"],sha=sha256(out/st["file"]),old_best=sel["best"],old_epoch=sel["epoch"],
        stop="patience" if st["bad"]>=16 else "budget",updates=(st["start"]+len(st["curve"]))*512))


def main(out,data,arm,seed):
    start=tick(torch.device("cpu"))
    device=configure(False,3)
    atomic_json(out/"device.json",environment(device))
    group=Cohort(out,data)
    tail=out.parent/f"{PREFIX}tail-{TAIL}"
    source,records,receipt=checked(tail)
    job,expected=PARENTS[arm,seed]
    old,sel=frozen(out,arm,seed,job,expected)
    parent=old.parent
    prev=read_json(parent/"model_run.json")
    if (prev["extension"]!=receipt or prev["seal"]!=group.meta["seal"] or prev["epochs"]!=72
        or sel["updates"]!=72*512 or source["cap"]!=64 or len(records)!=1024):raise ValueError("lineage")
    p=parent/"state.pt"
    lock=dict(revision=(out/"revision.txt").read_text().strip(),seed=seed,arm=arm,previous=job,
              old=sel["sha"],state_sha=sha256(p) if p.exists() else None,cohort=SEAL,test=JOB,
              patience=16,delta=.005,limit=LIMIT,lr="2e-4 cosine to 1e-5",selection="dev100 warm PSNR")
    bind(out,lock)
    torch.manual_seed(seed)
    net=Reader(arm).to(device)
    if not (out/"selected.json").exists():
        train=training(group.prior,tail,source,records)
        dev=[data_for(group.case(i,"dev")) for i in range(100)]
        fit(out,lock,parent,sel,net,device,train,dev)
        del train,dev
    chosen=read_json(out/"selected.json")
    if chosen["signature"]!=digest(lock) or chosen["sha"]!=sha256(out/chosen["file"]):raise ValueError("choice")
    net.load_state_dict(load(out/chosen["file"]))
    net.eval()
    bank=TestBank(out,data)
    for part,count in (("val",400),("test",500)):
        rows=[]
        for i in range(count):
            key=digest([chosen,part,i,bank.run["index"]])
            path=out/part/f"{i:03}.json"
            if not path.exists():
                if part=="val":
                    a=group.case(i)
                    cold,_=group.cold(i,a)
                else:a,cold=bank.case(i)
                y,dt=infer(net,data_for(a),device,i,timing=True)
                x,m=a["label"],a["mask"]
                r=dict(case=i,mask=raw(m),**evaluate(x,y[:,0],m,cold["prediction"][...,0]),
                       **regions(x,y[:,0],m),steady_ms=dt[2:,0].mean()*1000)
                atomic_json(path,dict(key=key,row=r))
            record=read_json(path)
            if record["key"]!=key:raise ValueError("resume")
            rows.append(record["row"])
            if i<2 or (i+1)%25==0:print("EXTEND",part,i+1,flush=True)
        if part=="val":
            if sum(r["frames"] for r in rows)!=67996:raise ValueError("val")
            table(out/"val.csv",rows)
    atomic_json(out/"run.json",dict(wall_s=tick(device)-start,source=bank.run["index"]))
    finish(out,rows,["curve.csv","dev100.csv","selected.json","val.csv"])


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
