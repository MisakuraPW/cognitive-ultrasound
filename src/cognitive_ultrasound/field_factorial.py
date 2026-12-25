"""Fresh gain 2^3. Run on compute nodes only. No feedback from test to training."""
import json
import os
import sys
import time
from pathlib import Path
from itertools import combinations

import numpy as np
import torch

from .field_data import load,sha,log,buckets,SPAN
from .field_final import receipt, FIELDS
from .field_mechanism import write_json,write_rows
from .field_model import FACTORS, FRESH_MODES
from .field_release import read
from .field_train import input_seed
from .field_resolve import Stage

METRICS=FIELDS+("all_temporal_mae","all_mse")
OLD="1720a5817c81dd6451413b471acd3dd8252586a8"


def require(ok,what):
    if not ok:
        raise ValueError(what)


def verify_base(out):
    import hashlib
    cfg=read(out,"protocol.json")
    sig=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    cp=load(out/"latest.pt")
    best=load(out/"best.pt")
    old=Stage("gain",out).choose(cp["curve"])[0]
    require(cfg["revision"]==OLD and cfg["mode"]=="fresh" and cfg["arm"]=="gain"
            and cfg["seed"]==811 and cp["signature"]==best["signature"]==sig
            and best["epoch"]==old["epoch"] and best["selection"]==old["selection"],"old lock")
    require((cp["epoch"],cp["start"],cp["micro"],len(cp["curve"]))==(13,240,24,12)
            and cp["tally"]["updates"]==86789 and cp["opt"]["state"],"old position")
    lengths=read(out,"lengths.json")["lengths"]["train"]
    groups=buckets(lengths,811,13)[:240]
    require(sum(lengths[i] for g in groups for i in g)==cp["summary"][-1]==1007480
            and 81206+sum((max(lengths[i] for i in g)+SPAN-1)//SPAN for g in groups)==86789,
            "old frame/update offset")
    require(all(torch.isfinite(v).all() for v in cp["net"].values()),"old state")
    write_json(out/"import.json",dict(source=2077545,sha256=sha(out/"latest.pt"),updates=86789,
        epoch=13,groups_done=240,frames=1007480,next_seed=input_seed(811,13,240,0),revision=OLD))
    log("BASE_VERIFIED",updates=86789)


def effects(values):
    # Rows are cases in the same locked manifest. Conventional factorial contrasts:
    # mean on the positive sign half minus mean on the negative sign half.
    x=np.array([values[k] for k in FACTORS],dtype=np.float64)
    require(x.shape[0]==8 and x.ndim==2 and np.isfinite(x).all(),"paired table")
    for size in (1,2,3):
        for axes in combinations("TDP",size):
            w=np.array([np.prod([1 if a in k else -1 for a in axes]) for k in FACTORS])
            yield "".join(axes), w@x/4


def summarize(root):
    reports={k:read(root/k,"summary.json") for k in FACTORS}
    require(len({r["index"] for r in reports.values()})==1,"manifest mismatch")
    rng=np.random.default_rng(811)
    bootstrap=rng.integers(0,500,size=(3000,500))
    rows=[]
    for mode in ("now","late"):
        for metric in METRICS:
            values={k:[s[metric] for s in r["cases"][mode]] for k,r in reports.items()}
            for term,d in effects(values):
                lo,hi=np.quantile(d[bootstrap].mean(1),[.025,.975])
                rows.append(dict(deadline=mode,metric=metric,term=term,mean=d.mean(),
                                 low=lo,high=hi,positive=int((d>0).sum()),n=len(d)))
    write_rows(root/"effects.csv",rows)
    write_json(root/"results.json",{k:{a:b for a,b in r.items() if a!="cases"} for k,r in reports.items()})


def report(root,key):
    out=root/key
    p=out/"gain"
    cfg=read(p,"protocol.json")
    done=read(p,"complete.json")
    cp=load(p/"latest.pt")
    curve=cp["curve"]
    lengths=read(p,"lengths.json")["lengths"]
    expected=Stage("gain",p).choose(curve)[0]
    require(len(curve)==24 and [r["epoch"] for r in curve]==list(range(1,25))
            and all(r["train_frames"]==1222063 and r["val_frames"]==84953
                    and r["arm"]==("warm" if r["epoch"]<=3 else "gain") for r in curve)
            and expected["epoch"]==done["chosen"]["epoch"]
            and expected["selection"]==done["chosen"]["selection"]
            and sha(p/"best.pt")==done["chosen"]["sha256"]
            and FRESH_MODES[cfg["mode"]]==key and cfg["seed"]==811,"training receipt")
    src=dict(signature=done["signature"],locked=done["chosen"])
    test,cases,coverage=receipt(p,src,lengths["test"])
    # Temporal error and MSE are in the signed test-case CSV.
    import csv
    with (p/"test-cases.csv").open() as f:
        for row in csv.DictReader(f):
            cases[row["mode"]][int(row["case"])].update({k:float(row[k]) for k in METRICS if k not in FIELDS})
    hits=np.zeros(112,dtype=np.int64)
    hist=np.zeros(112,dtype=np.int64)
    for i in range(500):
        bits=read(p/"test-cases",f"{i:04d}.json")["mask_bits"]
        m=np.unpackbits(np.frombuffer(bytes.fromhex(bits),dtype=np.uint8)).reshape(-1,112)[1:]
        hits+=m.sum(0,dtype=np.int64)
        gap=np.diff(np.where(m)[1].reshape(-1,14)).min(1)
        hist+=np.bincount(gap,minlength=112)
    write_rows(out/"coverage.csv",[dict(case=i,**v) for i,v in enumerate(coverage)])
    result=dict(key=key,index=cfg["index"],revision=cfg["revision"],seed=811,selected=done["chosen"],
        model=str(p/"best.pt"),mode=cfg["mode"],test=test,cases=cases,updates=done["updates"],
        train_s=sum(r["train_s"] for r in curve),validation_s=sum(r["val_s"] for r in curve),
        allocation_s_before_report=time.time()-int(os.environ["FACTOR_START"]),
        allocations_log=str(out/"allocations.tsv"),
        calibration=[json.loads(h.read_text()) for h in sorted(out.glob("*/calibration-*.json"))],
        frames=cfg["frames"],videos=cfg["videos"],job=os.environ["SLURM_JOB_ID"],
        hardware=[json.loads(h.read_text()) for h in sorted(out.glob("*/hardware-*.json"))],
        warm_column_hits=hits.tolist(),warm_min_gap_hist=hist.tolist())
    write_json(out/"summary.json",result)
    log("FACTOR_OK",arm=key,chosen=done["chosen"])


if __name__=="__main__":
    action,path,*rest=sys.argv[1:]
    if action=="verify":
        verify_base(Path(path))
    elif action=="report":
        report(Path(path),*rest)
    elif action=="summarize":
        root=Path(path)
        if all((root/k/"summary.json").exists() for k in FACTORS):
            summarize(root)
    else:
        raise ValueError(action)
