"""Paired 500-video benchmark. Validation and device-to-host auditing outside timings."""
from pathlib import Path
import sys
import traceback
import csv
import numpy as np
import torch
from .rb_hot import Hot
from .rb_choose import (setup,bind,read_json,atomic_json,table,tick,digest,raw,TestBank,reveal,report_bundle)


@torch.no_grad()
def execute(hot,name,x,init):
    device=hot.device
    n=len(x)
    history=[torch.empty((n,*v.shape[1:]),device=device) for v in (hot.z,hot.state,hot.prev)]
    dt=np.empty((n-1,3))
    images,masks=[],[]
    begin=tick(device)
    first=hot.start(name,init)
    interface=tick(device)-begin
    images.append(first)
    masks.append(init[1].cpu())
    audit=0.
    for i in range(n):
        if i:
            a=tick(device)
            mask=hot.plan()
            b=tick(device)
            # Only now, after the CPU receives the planned action, can the instrument reveal y.
            result=hot.consume(reveal(x[i:i+1],hot.mask))
            c=tick(device)
            dt[i-1]=[b-a,c-b,c-a]
            images.append(result)
            masks.append(mask)
        s=tick(device)
        for buf,item in zip(history,(hot.z,hot.state,hot.prev)):
            buf[i].copy_(item[0])
        audit+=tick(device)-s
    wall=tick(device)-begin
    row=dict(interface_s=interface,wall_with_snapshots_s=wall,snapshot_s=audit,
             warm_s=dt[:,2].sum(),first_warm_ms=dt[0,2]*1e3)
    for j,k in enumerate(("decision","update_read","serial")):
        v=dt[1:,j]*1e3
        row.update({k+"_ms":v.mean(),k+"_p50":np.median(v),k+"_p95":np.percentile(v,95)})
    return [torch.cat(images),torch.cat(masks),*history],row,dt


def check(x,a,base,graph):
    # Reference states come from 2026924. Compare full tensors, not averaged quality.
    result={}
    for k,p,q in zip(("image","mask","z","state","mu"),base,graph,strict=True):
        if k=="mask":
            if not (torch.equal(p,q) and np.array_equal(p.numpy(),a["mask"])):raise ValueError("action mismatch")
        else:
            if not torch.isfinite(q).all() or not torch.isfinite(p).all():raise ValueError(k)
            result[k+"_max"]=float((p-q).abs().max())
            if result[k+"_max"]>1.e-6:raise ValueError(str(result))
    result["archive_max"]=float((base[2]-torch.as_tensor(a["z"],device=x.device)).abs().max())
    if result["archive_max"]!=0.:raise ValueError(str(result))
    if raw(graph[2].cpu().numpy())!=raw(a["z"]):raise ValueError("FM hash")
    m=base[1].to(x.device)
    for pred in (base[0],graph[0]):
        if not torch.equal(pred*m[:,None],x*m[:,None]):raise ValueError("projection")
    result["exact"]=all(torch.equal(a,b) for a,b in zip(base,graph))
    return result


def main(out,data):
    device,group,nets,lock=setup(out,data,"hot")
    bank=TestBank(out,data)
    lock.update(source=bank.run["index"],bound=1.e-6,precision="FP32",fm_exact=True,
        timing="device resident to durable device image. Includes mask D2H, excludes snapshots. Cold posterior cached.")
    bind(out,lock)
    api=[Hot(nets,device,False),Hot(nets,device,True)]
    atomic_json(out/"capture.json",dict(capture_s=api[1].capture_s))
    rows=[]
    times=[]
    for i,name in enumerate(bank.names):
        path=out/"cases"/f"{i:03}.json"
        sig=digest([lock,i,bank.idx[i]])
        if not path.exists():
            a,cold=bank.case(i)
            x=torch.as_tensor(a["label"],device=device)
            init=[torch.as_tensor(v[None],device=device) for v in (
                cold["resume_posterior_samples"][...,-1],cold["mask"],cold["measurement"][...,0])]
            if i==0:
                for h in api:execute(h,name,x[:5],init)
            # Alternate which method runs first. Never share live history or advance RNG across passes.
            res={}
            for j in (i%2,1-i%2):res[j]=execute(api[j],name,x,init)
            diff=check(x,a,res[0][0],res[1][0])
            pair=[dict(case=i,frames=len(x),mode=mode,**res[j][1],**diff)
                  for j,mode in enumerate(("eager","graph"))]
            atomic_json(path,dict(sig=sig,pair=pair,times=[res[j][2].tolist() for j in (0,1)]))
            del res
        r=read_json(path)
        if r["sig"]!=sig:raise ValueError("resume")
        rows.extend(r["pair"])
        times.append(np.array(r["times"]))
        if i<3 or (i+1)%20==0:print("HOT",i+1,rows[-1]["exact"],rows[-1]["serial_ms"],flush=True)
    if len(rows)!=1000 or sum(r["frames"] for r in rows)!=2*88167:raise ValueError("coverage")
    table(out/"cases.csv",rows)
    summary=[]
    for j,mode in enumerate(("eager","graph")):
        v=np.concatenate([t[j,1:] for t in times])*1e3
        if len(v)!=87167:raise ValueError("steady")
        for k,key in enumerate(("decision","update_read","serial")):
            summary.append(dict(mode=mode,segment=key,n=len(v),mean_ms=v[:,k].mean(),
                                p50=np.median(v[:,k]),p95=np.percentile(v[:,k],95)))
    table(out/"summary.csv",summary)
    atomic_json(out/"run.json",dict(exact=sum(r["exact"] for r in rows[::2]),
        peak=torch.cuda.max_memory_allocated(),pass_tolerance=True))
    report_bundle(out,["model_run.json","device.json","cases.csv","summary.csv","capture.json","run.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("HOT_OK",500,88167,summary,flush=True)


if __name__=="__main__":
    folder=Path(sys.argv[1])
    try:main(folder,Path(sys.argv[2]))
    except Exception:
        atomic_json(folder/"failure.json",dict(trace=traceback.format_exc()))
        raise
