"""Private reconstruction memory. Frozen F0+score trajectories and dev-only selection."""
from pathlib import Path
import sys
from time import perf_counter as clock

import numpy as np
import torch

from .rb_train import (Reader, CLIP, BATCH, configure, generator, tick, data_for,
    clips, train_plan, snapshot, restore, load, save, infer, table, report_bundle, environment)
from .recon_bank import item, sha256, bind, digest, read_json, atomic_json, WEIGHT, SHA
from .rb_fullbank import inputs, record
from .rb_confirm import PREFIX
from .rb_long import TAIL, joined, checked
from .rb_metrics import measure_frames, summarize

BANK=2017729
ARMS=("bwmem","bmum","bupmem","bfmem")
SEEDS=(811,2718)
FIRST=24
LIMIT=72
WAIT=8
OLD={
 "bwmem":(2016907,"5010406ad194096757ffce52feae508863e7c5f378b129ca0f75a4feccb86510",
          "3725ff509d39881daac7ef518b627703851220a5165d24a8fa07feb2ce86a28b"),
 "bfmem":(2016908,"6700b9d605c023be33cc3233124c0ae86e1eed0ae4376de4e11d903f9ed51cef",
          "17a81b45b4cb18d8b3f626e859f45f30e323483df95255f0a3c50847e16612fe")
}


def schedule(lengths,epoch,seed):
    return clips(lengths,epoch,seed)+clips(lengths,epoch+1000,seed)


def optimizer(net):
    return torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.0001)


def verify_updates(net,state,steps):
    groups=state["param_groups"]
    if len(groups)!=1:raise ValueError("optimizer groups")
    g=groups[0]
    expected=optimizer(net).state_dict()["param_groups"][0]
    if any(g.get(k)!=v for k,v in expected.items()):raise ValueError("AdamW configuration")
    for p,i in zip(net.parameters(),g["params"],strict=True):
        rec=state["state"][i]
        if float(rec["step"])!=steps:raise ValueError("update count")
        for k in ("exp_avg","exp_avg_sq"):
            if rec[k].shape!=p.shape or not torch.isfinite(rec[k]).all():
                raise ValueError("optimizer moments")


def previous(out,net,lock):
    arm=net.arm
    job,state_sha,weight_sha=OLD[arm]
    path=out.parent/f"{PREFIX}long-{arm}-{job}"
    old=read_json(path/"model_run.json")
    sel=read_json(path/"selected.json")
    sig=read_json(path/"complete.json")["members"]
    for name in ("model_run.json","selected.json","curve.csv"):
        if sha256(path/name)!=sig[name]:raise ValueError("archive signature")
    expected=dict(revision="982850c607f670805be60e049904bcd12519c67f",
                  seed=811,arm=arm,seal=lock["seal"],extension=lock["extension"],
                  evaluation=lock["extra"],batch=BATCH,clip=CLIP,clips_per_case=2,
                  epochs=FIRST,params=lock["params"])
    if (any(old[k]!=v for k,v in expected.items()) or sel["signature"]!=digest(old)
        or sel["epoch"]!=FIRST or sel["sha"]!=weight_sha or sha256(path/sel["file"])!=weight_sha
        or sha256(path/"state.pt")!=state_sha):
        raise ValueError("old model or training data identity")
    q=load(path/"state.pt")
    st=q["stats"]
    if (st["signature"]!=digest(old) or st["epoch"]!=FIRST or
        [r["epoch"] for r in st["curve"]]!=list(range(1,FIRST+1))):
        raise ValueError("old curve")
    saved=load(path/sel["file"])
    if set(saved)!=set(net.state_dict()) or any(not torch.equal(v,q["weights"][k])
          or not torch.isfinite(v).all() for k,v in saved.items()):
        raise ValueError("snapshot is not the locked checkpoint")
    verify_updates(net,q["optimizer"],FIRST*512)
    return q,dict(job=job,sha=state_sha,from_epoch=FIRST,
                  plan="reconstructed from fixed code, seed, epoch and lengths")


def training(prior,tail,source,records):
    root,index=prior[:2]
    raw=[]
    for i in range(1024):
        path=tail/"tail"/f"{i:04}.npz"
        if (sha256(path)!=records[i]["sha"] or
            read_json(path.with_suffix(".json"))["source"]!=digest([source,index["train"][i]])):
            raise ValueError("training tail")
        with np.load(path,allow_pickle=False) as f:
            raw.append(joined(item(root,index,"train",i),f))
        if (i+1)%128==0:print("LOAD",i+1,flush=True)
    return raw


def evaluate_dev(net,dev,device):
    if len(dev)!=100:raise ValueError("development population")
    net.eval()
    scores=[]
    for i,a in enumerate(dev):
        pred,_=infer(net,a,device,i)
        err=pred[1:,0]-a["label"][1:].numpy()
        scores.append(float((10*np.log10(4/np.maximum(1e-12,(err**2).mean((1,2))))).mean()))
    if not np.isfinite(scores).all():raise FloatingPointError("development")
    return scores


def fit(out,net,lock,device,raw,dev):
    seed=lock["seed"]
    lengths=[len(r["z"]) for r in raw]
    plans=[digest(schedule(lengths,e,seed)) for e in range(1,LIMIT+1)]
    path=out/"state.pt"
    opt=optimizer(net)
    sig=digest(lock)
    stats=dict(signature=sig,done=0,curve=[],best=-1e9,bad=0,epoch=0,
               start=dict(from_epoch=0),plans=digest(plans))
    if path.exists():
        stats=restore(path,net,opt,sig)
        if stats["plans"]!=digest(plans):raise ValueError("changed sample plan")
    elif seed==811 and net.arm in OLD:
        try:
            q,info=previous(out,net,lock)
        except (ValueError,KeyError,FileNotFoundError) as err:
            stats["start"]["reason"]=str(err)
            print("RESTART_FROM_ZERO",err,flush=True)
        else:
            net.load_state_dict(q["weights"])
            opt.load_state_dict(q["optimizer"])
            stats.update(done=FIRST,start=info)
            stats["curve"]=[dict(epoch=r["epoch"],loss=r["loss"],reused=True,
                                train_s=r["train_s"],plan=plans[r["epoch"]-1]) for r in q["stats"]["curve"]]
    print("INITIAL",stats["start"],flush=True)
    # Epoch 24 is the first eligible checkpoint for all eight runs. Discard old dev32/bad.
    while stats["bad"]<WAIT:
        done=stats["done"]
        if done==FIRST and stats["epoch"]==0:
            epoch=FIRST
        elif done==LIMIT:break
        else:
            epoch=done+1
            net.train()
            t=tick(device)
            losses=train_plan(net,opt,raw,device,schedule(lengths,epoch,seed),
                              generator(device,"update",seed,epoch),epoch)
            if len(losses)!=512:raise ValueError("epoch length")
            stats["curve"].append(dict(epoch=epoch,loss=float(np.mean(losses)),reused=False,
                                      train_s=tick(device)-t,plan=plans[epoch-1]))
            stats["done"]=epoch
        if epoch>=FIRST:
            t=tick(device)
            scores=evaluate_dev(net,dev,device)
            val=float(np.mean(scores))
            stats["curve"][-1].update(dev=val,dev_s=tick(device)-t)
            stats["bad"]=0 if val>stats["best"]+.01 else stats["bad"]+1
            if val>stats["best"]:
                stats.update(best=val,epoch=epoch)
                save(out/f"best-{epoch}.pt",net.state_dict())
            stats.setdefault("scores",[]).append(scores)
            print("DEV100",epoch,val,stats["bad"],flush=True)
        snapshot(path,net,opt,stats)
    table(out/"curve.csv",stats["curve"])
    table(out/"dev100.csv",[dict(epoch=e,case=i,psnr=v)
           for e,s in enumerate(stats["scores"],FIRST) for i,v in enumerate(s)])
    best=out/f"best-{stats['epoch']}.pt"
    atomic_json(out/"selected.json",dict(file=best.name,sha=sha256(best),signature=sig,
        epoch=stats["epoch"],best=stats["best"],start=stats["start"],updates=stats["done"]*512,
        stop="patience" if stats["bad"]>=WAIT else "budget",plans=stats["plans"]))


def sections(x,y,m,z,dt):
    # State is carried for the whole video. Segment boundaries are metric slices only.
    q=measure_frames(x,y,m)
    n=len(x)
    rows=[]
    for group,left,right in (("full",1,n),("head",1,min(n,64)),("post64",64,n),
                             ("last16",max(1,n-16),n)):
        if right<=left:continue
        sl=slice(left-1,right)
        values=summarize(x[sl],y[sl],m[sl],z[sl],q[left-1:right-1])
        steady=dt[max(left,2):right]
        rows.append(dict(segment=group,first=left,last=right-1,warm=right-left,
                         **values,readout_s=dt[left:right].sum(),
                         steady_ms=1000*steady.mean() if len(steady) else None,
                         p95_ms=1000*np.quantile(steady,.95) if len(steady) else None))
    return rows


def main(out,data,arm,seed):
    if arm not in ARMS or seed not in SEEDS:raise ValueError("arm/seed")
    started=clock()
    parent=out.parent/f"{PREFIX}membank-{BANK}"
    prior,names,_,_,_,seal,extra=inputs(out,data)
    meta,idx,rec=checked(parent)
    tail=out.parent/f"{PREFIX}tail-{TAIL}"
    source,records,receipt=checked(tail)
    if (source["seal"]!=seal or source["cap"]!=64 or len(records)!=1024 or
        meta["seal"]!=seal or meta["extra"]!=extra or meta["names"]!=names or
        meta["f0"]!=WEIGHT or meta["score"]!=SHA or meta["dev_cap"]!=64 or
        meta["eval_cap"] is not None or len(idx["dev"])!=100 or len(idx["eval"])!=400
        or any(v["frames"]!=v["full"] for v in idx["eval"]) or
        sum(r["full"] for s in idx.values() for r in s)!=84953):
        raise ValueError("training, development or evaluation cohort")
    device=configure(False,3)
    torch.manual_seed(seed)
    net=Reader(arm).to(device)
    lock=dict(revision=(out/"revision.txt").read_text().strip(),arm=arm,seed=seed,
              bank=BANK,trajectories=rec,seal=seal,extension=receipt,extra=extra,
              params=sum(p.numel() for p in net.parameters()),clip=CLIP,batch=BATCH,
              epochs=LIMIT,first=FIRST,patience=WAIT,delta=.01,clips_per_case=2,
              selection="100 development videos, up to 64 frames, case mean warm PSNR")
    bind(out,lock)
    atomic_json(out/"device.json",environment(device))

    def get(part,i):
        return record(parent,prior,meta,idx,data,part,i)

    if not (out/"selected.json").exists():
        raw=training(prior,tail,source,records)
        dev=[data_for(get("dev",i)) for i in range(100)]
        fit(out,net,lock,device,raw,dev)
        del raw,dev
    sel=read_json(out/"selected.json")
    if sel["signature"]!=digest(lock) or sha256(out/sel["file"])!=sel["sha"]:raise ValueError("selection")
    net.load_state_dict(load(out/sel["file"]))
    net.eval()
    rows=[]
    t0=clock()
    for i in range(400):
        dest=out/"cases"/f"{i:03}.json"
        sig=digest([sel,i,idx["eval"][i]])
        if not dest.exists():
            a=get("eval",i)
            t=clock()
            pred,times=infer(net,data_for(a),device,i,timing=True)
            elapsed=clock()-t
            dt=times[:,0]
            segments=sections(a["label"],pred[:,0],a["mask"],a["z"],dt)
            vals=[dict(case=i,arm=arm,seed=seed,frames=len(dt),first_warm_ms=1000*dt[1],
                       readout_wall_s=elapsed,**v) for v in segments]
            atomic_json(dest,dict(signature=sig,rows=vals))
        value=read_json(dest)
        if value["signature"]!=sig:raise ValueError("invalid resume")
        rows+=value["rows"]
        if (i+1)%16==0:print("FULL_EVAL",i+1,flush=True)
    coverage={g:dict(n=len(s),warm=sum(r["warm"] for r in s))
              for g in ("full","head","post64","last16") for s in [[r for r in rows if r["segment"]==g]]}
    if (coverage["full"]["n"]!=400 or coverage["head"]["warm"]!=25183
        or coverage["full"]["warm"]!=25183+coverage["post64"]["warm"]
        or coverage["full"]["warm"]+400!=sum(v["full"] for v in idx["eval"])):
        raise ValueError("coverage")
    table(out/"cases.csv",rows)
    atomic_json(out/"run.json",dict(wall_s=clock()-started,evaluation_s=clock()-t0,
                peak=torch.cuda.max_memory_allocated(),coverage=coverage))
    report_bundle(out,["device.json","model_run.json","selected.json","curve.csv",
                       "dev100.csv","cases.csv","run.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("MEMORY_OK",arm,seed,coverage,flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
