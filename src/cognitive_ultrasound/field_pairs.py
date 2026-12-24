"""Summarise the registered comparisons without inferring a winner from test scores.

No image, model, checkpoint tensor or training dataset is read. The original 500
rows remain on SHARE. Cross-arm computation is paired on the same ordered manifest.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

import numpy as np

from .field_data import sha
from .field_mechanism import lock, write_json, write_rows
from .field_model import VARIANTS

CONTRASTS = (("carry","fresh"), ("detail","carry"), ("through","carry"),
             ("direct","fresh"), ("direct","carry"))
MEASURES = ("all_psnr","all_ssim","all_unobserved_mae","all_mae",
            "all_temporal_mae","tail_psnr","cold_psnr")
DIAG = ("now_db","late_db","prior","after_local","center","ensemble",
        "var","sharp","age","overlap","energy","spread")


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def csv_rows(file):
    with file.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def assemble(rows,lengths,mode,fields):
    group = [r for r in rows if r.get("mode","validation")==mode]
    n = len(lengths)
    if len(group)!=n or [int(r["case"]) for r in group]!=list(range(n)):
        raise ValueError("case mismatch")
    if mode=="validation":
        if any(float(r["valid"])!=t or float(r["warm"])!=t-1
               for r,t in zip(group,lengths,strict=True)):
            raise ValueError("wrong frame counts")
    else:
        if any(int(r["frames"])!=t or int(r["lines"])!=14 or
               int(r["wait_frames"])!=int(mode=="late") or float(r["projection"])!=0
               for r,t in zip(group,lengths,strict=True)):
            raise ValueError("different test protocol")
    table = {key:np.asarray([float(r[key]) for r in group],dtype=np.float64)
             for key in fields}
    if not all(np.isfinite(x).all() and x.shape==(n,) for x in table.values()):
        raise ValueError("invalid statistics")
    return table


def signed(folder,seed,variant,signature):
    proto=load(folder/"protocol.json")
    test=load(folder/"test.json")
    chosen=load(folder/"locked.json")
    done=load(folder/"complete.json")
    index=load(folder/"lengths.json")
    if not (index["split"]==signature and
            proto["index"]==done["dataset"]==hashlib.sha256(
                json.dumps(index,sort_keys=True).encode()).hexdigest() and
            proto["seed"]==seed and proto["mode"]==variant and
            proto["particles"]==4 and proto["cold"]==4 and proto["warm"]==2 and
            proto["revision"]==(folder/"revision.txt").read_text().strip()==done["revision"] and
            hashlib.sha256(json.dumps(proto,sort_keys=True).encode()).hexdigest()==done["signature"] and
            test["checkpoint"]==chosen==done["chosen"] and
            test["signature"].startswith(done["signature"]+"/"+chosen["sha256"]+"/") and
            done["test_sha256"]==sha(folder/"test.json") and
            test["case_sha256"]==sha(folder/"test-cases.csv") and
            test["budget"]==14 and test["projection"]==0 and
            test["cases"]==500 and test["frames"]==88167 and test["timing"]=="sparse-stream-v1"):
        raise ValueError("unverified result "+str(folder))
    ls=index["lengths"]
    if len(ls["val"])!=500 or len(ls["test"])!=500 or sum(ls["val"])!=84953 or sum(ls["test"])!=88167:
        raise ValueError("invalid cohort")
    hist=csv_rows(folder/"history.csv")
    best=max(hist,key=lambda z:float(z["selection"]))
    if len(hist)!=done["epochs"] or chosen["epoch"]!=int(best["epoch"]) or chosen["selection"]!=float(best["selection"]):
        raise ValueError("selection lock failed")
    v=assemble(csv_rows(folder/"validation-best.csv"),ls["val"],"validation",DIAG)
    for k,x in v.items():
        np.testing.assert_allclose(x.mean(),float(best[k]),rtol=1.e-8,atol=1.e-9)
    lines=csv_rows(folder/"test-cases.csv")
    if len(lines)!=1000:
        raise ValueError("test row count")
    folds={"validation":v}
    for mode in ("now","late"):
        r=assemble(lines,ls["test"],mode,MEASURES)
        folds[mode]=r
        np.testing.assert_allclose(r["all_mae"],r["all_unobserved_mae"]*98/112,
                                   rtol=1.e-5,atol=2.e-7)
        for k,x in r.items():
            np.testing.assert_allclose(x.mean(),test["metrics"][mode][k],rtol=1.e-8,atol=1.e-9)
    np.testing.assert_array_equal(folds["now"]["cold_psnr"],folds["late"]["cold_psnr"])
    mark=dict(tag=folder.name,revision=done["revision"],weight=chosen["sha256"],
              index=done["dataset"],test=done["test_sha256"],table=test["case_sha256"],
              val=sha(folder/"validation-best.csv"))
    return folds,mark

def summarise(folds,seed=1601,boots=5000):
    if set(folds)!=set(VARIANTS):
        raise ValueError("all arms required")
    ledger=[]
    for mode in ("validation","now","late","change"):
        n=len(folds["carry"]["validation" if mode=="validation" else "now"][
            "ensemble" if mode=="validation" else "all_psnr"])
        bs=np.random.default_rng(seed+int(mode=="validation")).integers(0,n,size=(boots,n))
        def record(arm,base,key,delta):
            x=np.asarray(delta,dtype=np.float64)
            if x.shape!=(n,) or not np.isfinite(x).all():
                raise ValueError("invalid differences")
            point=float(x.mean())
            a,b=np.quantile(x[bs].mean(axis=1),[.025,.975])
            ledger.append(dict(mode=mode,arm=arm,base=base,metric=key,cases=n,
                               mean=point,lo=float(a),hi=float(b),
                               median=float(np.median(x)),positive=int((x>0).sum()),
                               equal=int((x==0).sum())))
        if mode=="change":
            for name in VARIANTS:
                f=folds[name]
                for k in MEASURES:
                    if k!="cold_psnr":
                        record(name,"same-now",k,f["late"][k]-f["now"][k])
        else:
            for arm,base in CONTRASTS:
                x,y=folds[arm][mode],folds[base][mode]
                for key in x:
                    record(arm,base,key,x[key]-y[key])
    return ledger


def main(out,seed):
    _,_,digest=lock()
    source={}
    folds={}
    for name in VARIANTS:
        paths=list(out.parent.glob(f"{name}-s{seed}-*/complete.json"))
        if len(paths)!=1:
            raise ValueError("missing or duplicated registered condition "+name)
        folds[name],source[name]=signed(paths[0].parent,seed,name,digest)
    if len({v["index"] for v in source.values()})!=1:
        raise ValueError("different manifests")
    rows=summarise(folds)
    write_rows(out/"paired.csv",rows)
    packet=dict(sources=source,cohort=digest,fold_size=500,bootstrap=5000,
                revision=(out/"revision.txt").read_text().strip(),
                seed=seed,sha256=sha(out/"paired.csv"),job=os.environ["SLURM_JOB_ID"])
    write_json(out/"complete.json",packet)
    print("PAIRS_OK",len(rows),packet["sha256"],flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
