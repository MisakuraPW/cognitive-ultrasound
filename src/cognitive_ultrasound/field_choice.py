"""Blind selection on one card. Never open any test images or test results."""
import json
import os
import sys
from pathlib import Path
import time

import numpy as np
import torch

from .field_data import cohort,log
from .field_mechanism import read,write_rows,write_json
from .field_model import VARIANTS
from .field_response import prepare_net
from .field_test import Online,check,passes
from .field_train import configure

BAND=.02
CLOCK_BAND=.02


def rank(rows,band=BAND,*,variants=VARIANTS):
    """Validation score, same-card timing, then size. Do not reward timing jitter."""
    if {r["variant"] for r in rows}!=set(variants) or len(rows)!=len(variants):
        raise ValueError("one result per registered architecture")
    if len(set((r["card"],r["node"],r["runtime"],r["fold"]) for r in rows))!=1:
        raise ValueError("mixed benchmark protocols")
    if not all(np.isfinite(r["score"]) and np.isfinite(r["ms"]) and r["ms"]>0
               and r["resident_bytes"]>0 for r in rows):
        raise ArithmeticError("invalid summary")
    best=max(r["score"] for r in rows)
    quality=[r for r in rows if r["score"]>=best-band-1.e-10]
    ms=min(r["ms"] for r in quality)
    cost=[r for r in quality if r["ms"]<=ms*(1+CLOCK_BAND)+1.e-10]
    winner=min(cost,key=lambda r:(r["resident_bytes"],-r["score"],r["variant"]))
    return dict(winner=winner,within_db=[r["variant"] for r in quality],
                within_clock=[r["variant"] for r in cost],db=band,clock_ratio=CLOCK_BAND)


def sequence(i,variants=VARIANTS):
    # With 500 cases and 5 arms, each arm occupies each order slot 100 times.
    v=list(variants)
    if (i//len(v))%2:v.reverse()
    j=i%len(v)
    return v[j:]+v[:j]


def solution_folders(root,seed):
    folders={}
    for key in VARIANTS:
        matches=list(root.glob(f"{key}-s{seed}-*/locked.json"))
        if len(matches)!=1:
            raise ValueError((key,"expected exactly one complete lock for this seed"))
        path=matches[0].parent
        if not path.name.split("-")[-1].isdigit():
            raise ValueError(path.name)
        folders[key]=path
    return folders


def bytes_at_warm(api):
    arrays=(*api.b,*api.s,*api.net.parameters(),*api.net.buffers())
    return sum(a.numel()*a.element_size() for a in arrays)


def paired(rows,keys):
    diff={}
    rgen=np.random.default_rng(1537)
    bs=rgen.integers(0,len(rows),size=(3000,len(rows)))
    for ref,arm in (("fresh","carry"),("carry","detail"),("carry","through"),
                    ("fresh","direct"),("carry","direct")):
        for k in keys:
            d=np.asarray([a[arm][k]-a[ref][k] for a in rows])
            lo,hi=np.quantile(d[bs].mean(1),[.025,.975])
            diff[f"{arm}-{ref}_{k}"]=[float(d.mean()),float(lo),float(hi),int((d>0).sum())]
    return diff


def assess(target,m,y,late,clock):
    ns=len(target)
    row=dict(frames=ns)
    for deadline,output in (("now",y),("late",late)):
        diff=output.astype(np.float64)-target
        if np.any(diff.transpose(0,2,1)[m]):
            raise ValueError("projection")
        v=clock[deadline]
        times=np.array(v["dt"],dtype="d")
        psnr=10*np.log10(4/np.mean(diff*diff,axis=(1,2)).clip(min=1.e-12))
        row[deadline+"_db"]=float(psnr.mean())
        # Match speedbench.measurements on [-1,1], including the unscaled MAE.
        row[deadline+"_mae"]=float(np.abs(diff).mean())
        row[deadline+"_unobserved_mae"]=float(np.abs(diff).transpose(0,2,1)[~m].mean())
        row[deadline+"_cold"]=float(times[0,1])
        row[deadline+"_first"]=float(times[1,1])
        row[deadline+"_ms"]=float(times[2:,1].mean())
        row[deadline+"_decision"]=float(times[2:,0].mean())
        row[deadline+"_wall"]=v["wall"]
    row["score"]=(row["now_db"]+row["late_db"])/2
    row["ms"]=(row["now_ms"]+row["late_ms"])/2
    return row


def aggregate(rows,key):
    seq=[v[key] for v in rows]
    weights=np.array([r["frames"]-2 for r in seq])
    metrics={}
    for k in seq[0]:
        v=[r[k] for r in seq]
        if k.endswith(("_ms","_decision")) or k=="ms":
            metrics[k]=float(np.average(v,weights=weights))
        elif k.endswith("_wall") or k=="frames":
            metrics[k]=sum(v)
        else:
            metrics[k]=float(np.mean(v))
    for kind in ("now","late"):
        metrics[kind+"_fps"]=metrics["frames"]/metrics[kind+"_wall"]
    return metrics


@torch.no_grad()
def main(out,data,seed):
    start=time.monotonic()
    device=configure(seed)
    names,ns,index=cohort(out,data)
    folders=solution_folders(out.parent,seed)
    nets={}
    src={}
    for key,path in folders.items():
        model,sig,locked=prepare_net(path,index,device)
        protocol=json.loads((path/"protocol.json").read_text())
        if protocol["seed"]!=seed or model.flow.variant!=key:
            raise ValueError("source mismatch")
        nets[key]=model
        src[key]=dict(folder=path.name,signature=sig,locked=locked)
    per,cases,frozen,stamp=benchmark(out,data,device,names,ns,index,nets,src,start)
    decision=rank(per)
    result=dict(registered=frozen,values=per,
                paired=paired(cases,["now_db","late_db","score","ms"]),**decision)
    write_rows(out/"cases.csv",[dict(case=i,arm=k,**r[k]) for i,r in enumerate(cases) for k in VARIANTS])
    write_rows(out/"benchmark.csv",per)
    write_json(out/"result.json",result)
    write_json(out/"complete.json",dict(stamp=stamp,winner=decision["winner"]["variant"],
        seconds=time.monotonic()-start,job=os.environ["SLURM_JOB_ID"]))
    log("BENCH_LOCKED",**decision)


@torch.no_grad()
def benchmark(out,data,device,names,ns,index,nets,src,start):
    keys=tuple(nets)
    # Quantitative selection uses a second, shared validation stream and the
    # deployment interface. The original validation scores are reported separately.
    sample=torch.from_numpy(read(data/"val"/names["val"][0])[:25]).to(device)
    eager={key:Online(model,device) for key,model in nets.items()}
    api={}
    try:
        for key,net in nets.items():
            api[key]=Online(net,device,True)
            check(api[key],eager[key],sample)
        backend="cuda-graph"
    except (AssertionError,RuntimeError) as error:
        log("SAME_BACKEND_EAGER",reason=str(error)[:300])
        api=eager
        backend="eager"
    for key in keys:
        passes(api[key],sample,"validation-warmup",0)
    common=dict(runtime=backend,card=torch.cuda.get_device_name(),fold=index,
                node=os.environ.get("SLURMD_NODENAME",os.uname().nodename),
                device_id=str(getattr(torch.cuda.get_device_properties(0),"uuid","unspecified")))
    frozen=dict(sources=src,common=common,revision=(out/"revision.txt").read_text().strip())
    # Do not mix timing from another device after preemption. The source weights
    # remain frozen. An interrupted previous timing record stays in its own folder.
    import hashlib
    stamp=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
    dest=out/("bench-"+stamp[:16])
    dest.mkdir(exist_ok=True)
    cases=[]
    for i,name in enumerate(names["val"]):
        file=dest/f"{i:04d}.json"
        if file.exists():
            item=json.loads(file.read_text())
            if item["stamp"]!=stamp or item["case"]!=i:
                raise ValueError("mixed outputs")
            rows=item["rows"]
        else:
            x=read(data/"val"/name)
            z=torch.from_numpy(x).to(device)
            rows={}
            for key in sequence(i,keys):
                m,now,late,times=passes(api[key],z,name,i)
                rows[key]=assess(x,m,now,late,times)
            write_json(file,dict(stamp=stamp,case=i,rows=rows))
        if [rows[k]["frames"] for k in keys]!=[ns["val"][i]]*len(keys):
            raise ValueError("incomplete validation")
        cases.append(rows)
        if i%25==24:log("COMMON_VALIDATION",videos=i+1,seconds=time.monotonic()-start)
    per=[]
    for key in keys:
        stats=aggregate(cases,key)
        per.append(dict(variant=key,**common,**stats,
            resident_bytes=bytes_at_warm(api[key]),weights=sum(p.numel() for p in nets[key].parameters()),
            chosen_epoch=src[key]["locked"]["epoch"],first_stream=src[key]["locked"]["selection"]))
    return per,cases,frozen,stamp


if __name__=="__main__":
    with torch.cuda.stream(torch.cuda.Stream(device="cuda:0")):
        main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
