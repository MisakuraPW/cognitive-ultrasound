"""One job from independent initialisation to validation, selection and full test."""
import gc
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .field_data import BATCH,SPAN,buckets,cohort,host_batch,load,log,save,sha,stream
from .field_mechanism import write_json,write_rows
from .field_model import Engine
from .field_runtime import calibrate
from .field_steps import FIT,VAL,sample

EPOCHS,MIN_EPOCHS,PATIENCE,DELTA=24,8,6,.005
WARMUP=600
LR=6.e-4


def configure(seed):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The registered training implementation requires CUDA BF16")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    return torch.device("cuda:0")


def lrate(epoch,progress,update):
    frac=min(1.,max(0.,(epoch-1+progress)/EPOCHS))
    return LR*min(1.,(update+1)/WARMUP)*(.075+.925*(1+math.cos(math.pi*frac))/2)


def soft_noise(epoch):
    # On-policy training from the first video, decaying exploration. No template bank.
    return max(0.,.48*(1-(epoch-1)/6))


def input_seed(seed,epoch,i,t):
    return int(hashlib.sha256(f"v1/{seed}/{epoch}/{i}/{t}".encode()).hexdigest()[:15],16)


def training_epoch(net,opt,run,data,names,lengths,d,seed,e,start,stats,tally,interval=120):
    groups=buckets(lengths["train"],seed,e)
    expected=sum(sum(lengths["train"][i] for i in g) for g in groups[:start])
    if expected!=int(stats[-1]):
        raise ValueError("resume skipped or duplicated a frame")
    n=len(groups)
    net.train()
    stage=getattr(net,"stage",None)
    temperature=1. if stage else soft_noise(e)
    log("TRAIN_EPOCH",epoch=e,start=start,groups=n,explore=stage.arm if stage else temperature)
    begin=previous=time.monotonic()
    totals=torch.as_tensor(stats,dtype=torch.float64,device=d).clone()
    updates=tally["updates"]
    elapsed=tally["train_s"]
    seen=expected
    processed=0
    params=tuple(net.parameters())
    grad_max=torch.zeros((),device=d)
    for i,x,ls,count in stream(data,"train",names,lengths,groups,start,d):
        states=None
        for t in range(0,len(x)-2,SPAN):
            q=sample(x[t:t+SPAN+2],ls-t,net.flow.d,input_seed(seed,e,i,t),True,temperature,probe=stage is not None)
            vals,states=run.step(q,states,True)
            totals.add_(vals)
            norm=torch.nn.utils.clip_grad_norm_(params,1.,foreach=True)
            grad_max=torch.maximum(grad_max,norm)
            torch._assert_async(torch.isfinite(norm),"nonfinite gradient")
            opt.param_groups[0]["lr"]=lrate(e,(i+t/(len(x)-2))/n,updates)
            opt.step()
            updates+=1
        seen+=count
        processed+=1
        # Check validity once per video batch and bound the CPU launch backlog.
        if int(totals[-1])!=seen:
            raise ValueError("invalid padding or resume")
        check=time.monotonic()
        if processed==1 or check-previous>interval or i+1==n:
            summary=totals.tolist()
            if not np.isfinite(summary).all() or not torch.isfinite(grad_max).item():
                raise FloatingPointError("invalid training output")
            dt=check-begin
            rate=(seen-expected)/max(.001,dt)
            log("TRAIN",epoch=e,group=i+1,groups=n,frames=seen,fps=round(rate,2),
                updates=updates,sec=round(elapsed+dt,2),peak_gb=round(torch.cuda.max_memory_allocated()/2**30,2),
                read_mse=summary[4]/seen,learning_rate=opt.param_groups[0]["lr"],max_grad=float(grad_max))
            yield i+1,summary,dict(updates=updates,train_s=elapsed+dt),i+1==n
            previous=time.monotonic()
    if seen!=sum(lengths["train"]):
        raise ValueError("incomplete epoch")


@torch.no_grad()
def validate(net,run,data,names,lengths,d):
    net.eval()
    columns=net.stage.val if hasattr(net,"stage") else VAL
    plan=buckets(lengths["val"],0,0)
    rows=[]
    for i,x,ls,count in stream(data,"val",names,lengths,plan,0,d):
        states=None
        values=torch.zeros((BATCH,len(columns)),device=d,dtype=torch.float64)
        for t in range(0,len(x)-2,SPAN):
            q=sample(x[t:t+SPAN+2],ls-t,net.flow.d,input_seed(71827,0,i,t),False)
            stats,states=run.step(q,states,False)
            values+=stats
        raw=values.cpu().numpy()
        if int(raw[:,-2].sum())!=count:
            raise ValueError("invalid validation count")
        for k,j in enumerate(plan[i]):
            v=raw[k]
            if v[-2]!=lengths["val"][j] or v[-1]!=v[-2]-1:
                raise ValueError("incomplete validation case")
            v[:2]/=v[-2]
            v[2:-2]/=v[-1]
            rows.append(dict(case=j,**{name:float(x) for name,x in zip(columns,v,strict=True)
                                      if name!="detail_err" or net.flow.d==2}))
    rows.sort(key=lambda r:r["case"])
    if [r["case"] for r in rows]!=list(range(len(names["val"]))):
        raise ValueError("duplicate validation example")
    mean={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("case","valid","warm")}
    if not np.isfinite(list(mean.values())).all():
        raise FloatingPointError("nonfinite validation")
    return rows,mean


def choose(curve):
    best=max(curve,key=lambda r:r["selection"])
    mark=-float("inf")
    stale=0
    for r in curve:
        if r["selection"]>mark+DELTA:
            mark=r["selection"]
            stale=0
        else:
            stale+=1
    done=len(curve)>=EPOCHS or (len(curve)>=MIN_EPOCHS and stale>=PATIENCE)
    return best,stale,done


def commit_checkpoint(out,net,opt,sig,cal,epoch,start,summary,tally,curve,validated=False):
    save(out/"latest.pt",dict(signature=sig,net=net.state_dict(),opt=opt.state_dict(),micro=cal["micro"],
         epoch=epoch,start=start,summary=summary,tally=tally,curve=curve,validated=validated))


def fit(net,out,d,data,names,lengths,seed,sig):
    stage=getattr(net,"stage",None)
    columns=stage.fit if stage else FIT
    select=stage.choose if stage else choose
    path=out/"latest.pt"
    curve=[]
    updates=0
    epoch,start=1,0
    summary=[0.]*len(columns)
    tally=dict(updates=updates,train_s=0.)
    micro=None
    opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=1.e-4,betas=(.9,.99),fused=True)
    if path.exists():
        cp=load(path)
        if cp["signature"]!=sig:
            raise ValueError("incompatible checkpoint")
        net.load_state_dict(cp["net"])
        opt.load_state_dict(cp["opt"])
        micro=cp["micro"]
        epoch,start,curve=cp["epoch"],cp["start"],cp["curve"]
        summary,tally=cp["summary"],cp["tally"]
        del cp
        log("RESUMED",epoch=epoch,start=start,updates=tally["updates"])
    elif stage and stage.parent:
        cp=load(stage.parent/"latest.pt")
        stage.check(cp)
        net.load_state_dict(cp["net"])
        opt.load_state_dict(cp["opt"])
        epoch,curve,tally,micro=cp["epoch"],cp["curve"],cp["tally"],cp["micro"]
        del cp
    if curve and select(curve)[2]:
        return curve
    # All calibration images come from train, no optimizer steps, no RNG shared.
    ids=sorted(range(len(names["train"])),key=lambda i:abs(lengths["train"][i]-160))[:BATCH]
    x,ls,_=host_batch(data/"train",names["train"],lengths["train"],ids)
    runtime,cal=calibrate(net,x[:2*SPAN+2].to(d),ls.to(d),micro)
    del x,ls
    write_json(out/("calibration-"+os.environ.get("SLURM_JOB_ID","local")+".json"),cal)
    for e in range(epoch,EPOCHS+1):
        for i,stats,tracker,end in training_epoch(net,opt,runtime,data,names,lengths,d,seed,e,start,summary,tally):
            summary,tally=stats,tracker
            commit_checkpoint(out,net,opt,sig,cal,e,i,summary,tally,curve)
        start_val=time.monotonic()
        log("VAL_EPOCH",epoch=e,frames=sum(lengths["val"]))
        raw,m=validate(net,runtime,data,names,lengths,d)
        duration=time.monotonic()-start_val
        # Video-weighted PSNR, equal weight for the two output deadlines.
        value=.5*(m["now_db"]+m["late_db"])
        rec=dict(epoch=e,updates=tally["updates"],train_s=tally["train_s"],val_s=duration,
                 train_frames=int(summary[-1]),val_frames=sum(lengths["val"]),selection=value,
                 **{"train_"+k:float(x/summary[-1]) for k,x in zip(columns[:-1],summary[:-1],strict=True)},**m)
        if stage:
            stage.summarize(rec,summary)
        curve.append(rec)
        best,stale,done=select(curve)
        if e==best["epoch"]:
            save(out/"best.pt",dict(signature=sig,net=net.state_dict(),epoch=e,selection=value))
            write_rows(out/"validation-best.csv",raw)
        log("EPOCH_END",best=best["epoch"],patience=stale,**rec)
        write_rows(out/"history.csv",curve)
        start=0
        summary=[0.]*len(columns)
        tally=dict(updates=tally["updates"],train_s=0.)
        commit_checkpoint(out,net,opt,sig,cal,e+1,start,summary,tally,curve,True)
        if done:
            break
    return curve


def main(out,data,variant,seed,stage=None):
    d=configure(seed)
    begin=time.monotonic()
    names,lengths,index=cohort(out,data)
    rev=(out/"revision.txt").read_text().strip()
    protocol=dict(revision=rev,index=index,mode=variant,seed=seed,batch=BATCH,span=SPAN,
        epochs=EPOCHS,patience=PATIENCE,delta=DELTA,min_epochs=MIN_EPOCHS,
        videos={s:len(ns) for s,ns in lengths.items()},frames={s:sum(ns) for s,ns in lengths.items()},
        train="BF16 convolution, FP32 state and loss, fused AdamW",validation="FP32, TF32 disabled",
        acquisition="cold fixed, then history-only learned free 14/112",cold=4,warm=2,
        particles=4,selection="case mean, equal immediate and one-frame delayed PSNR",
        target="measured EchoNet polar images, no teacher")
    if stage:
        protocol.update(stage.protocol(variant,seed,index))
    if variant=="empirical":
        protocol.update(parent="direct",role="conditional ensemble score diagnostic only",
                        training_score="fair at cold, empirical at warm, both slots",
                        validation_sharp="always fair for historical comparability")
    sig=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    job=os.environ.get("SLURM_JOB_ID","local")
    device=dict(name=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                python=platform.python_version(),torch=str(torch.__version__),cuda=str(torch.version.cuda),
                cudnn=torch.backends.cudnn.version(),node=platform.node(),job=job)
    if (out/"protocol.json").exists() and json.loads((out/"protocol.json").read_text())!=protocol:
        raise ValueError("different protocol")
    write_json(out/"protocol.json",protocol)
    write_json(out/f"hardware-{job}.json",device)
    # Convolution weights use channels-last storage, never Conv1d policy weights.
    net=Engine(variant).to(d)
    if stage:
        net.stage=stage
        stage.net=net
    for layer in net.modules():
        if isinstance(layer,torch.nn.Conv2d):
            layer.to(memory_format=torch.channels_last)
    log("BEGIN",config=protocol,signature=sig,device=device,
        parameters=sum(p.numel() for p in net.parameters()))
    curve=fit(net,out,d,data,names,lengths,seed,sig)
    if stage and stage.arm=="warm":
        stage.release(out,sig,curve)
        return
    best=(stage.choose if stage else choose)(curve)[0]
    cp=load(out/"best.pt")
    if cp["signature"]!=sig or cp["epoch"]!=best["epoch"] or cp["selection"]!=best["selection"]:
        raise ValueError("invalid locked weights")
    net.load_state_dict(cp["net"])
    net.zero_grad(set_to_none=True)
    del cp
    gc.collect()
    torch.cuda.empty_cache()
    selected=dict(epoch=best["epoch"],selection=best["selection"],sha256=sha(out/"best.pt"))
    write_json(out/"locked.json",selected)
    from .field_test import test
    result=test(out,net,d,data,names,lengths,selected,sig)
    done=dict(signature=sig,revision=rev,chosen=selected,epochs=len(curve),
              updates=curve[-1]["updates"],test_sha256=sha(out/"test.json"),job=job,
              dataset=index,invocation_s=time.monotonic()-begin)
    write_json(out/"complete.json",done)
    log("FIELD_OK",**done,quality={k:v["all_psnr"] for k,v in result["metrics"].items()})


if __name__=="__main__":
    # Graph warmup, capture and replay use the same non-default stream.
    with torch.cuda.stream(torch.cuda.Stream(device="cuda:0")):
        main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
