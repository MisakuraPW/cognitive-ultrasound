"""Extra 200 validation cases + 104 historical development cases. No test access."""
from pathlib import Path
import sys
import numpy as np
from .cross_lock import plan,artifact,read,fetch,commit_array,truth,official_seed
from .fusion_eval import (official,policies,case_file,locked,fingerprint,SHA,WEIGHT,
                          sha256,digest,bind,read_json,atomic_json)
from .fusion_bench import shared_info
from .recon_bank import acquire,windows

LONG="flow-student-belief-fusion-long-1978953"
CROSS="flow-student-belief-cross-1975382"


def expansion(full,first,dev):
    extra=full[300:]+full[:104]
    if (len(full)!=500 or len(set(full))!=500 or full[204:300]!=first or full[104:204]!=dev
        or len(extra)!=304 or len(set(extra+first+dev))!=500):
        raise ValueError("overlap")
    return extra


def context(out,data):
    _,base,c,v=locked(out,data)
    ref,info=shared_info(out,data)
    _,full,_=plan()
    names=expansion(full,info["names"][:96],v["cases"])
    if set(names)&set(c["groups"]["test"]+c["groups"]["train"]):raise ValueError("split")
    run=dict(revision=(out/"revision.txt").read_text().strip(),names=names,source=digest(info),
             score=SHA,f0=WEIGHT,seed=info["seed"],official=info["official"],cap=64,
             files={n:fingerprint(data/"val"/n) for n in names})
    bind(out,run)
    return base,c,run,ref,info


def cold(out,data,checkpoint):
    from .student_casl import cold_archive
    _,c,run,ref,info=context(out,data)
    old=out.parent/("casl-flow-handoff-"+str(c["cold_job"]))
    if sha256(old/"manifest.json")!=c["cold_source_manifest"]:raise ValueError("cold source")
    sources=[(ref,info)]
    for parent in [out.parent/LONG,out.parent/CROSS]:
        if (parent/"model_run.json").is_file():
            p=read_json(parent/"model_run.json")
            if p.get("official")==run["official"] and p.get("seed")==run["seed"]:
                sources.append((parent,p))
    engine=None
    for i,n in enumerate(run["names"]):
        file=artifact(out,"cold",n)
        key=digest([run,n])
        if fetch(file,key) is not None:continue
        x=truth(data,"development",n,2)
        for parent,p in sources:
            if n in p["names"] and artifact(parent,"cold",n).is_file():
                _,a,_=read(parent,data,n,p)
                origin=parent.name
                break
        else:
            if case_file(old/"cold","development",n).is_file():
                a,origin=cold_archive(old,"development",n,x,run["seed"])
            else:
                if engine is None:engine=official(checkpoint,run)
                a=engine.cold(x[0],official_seed(run["seed"],n))
                origin="live"
        commit_array(file,a,source=key,origin=origin)
        if i%16==0:print("EXTRA_COLD",i+1,origin,flush=True)


def build(out,data):
    import torch
    base,_,run,ref,info=context(out,data)
    if sha256(base/"selected.pt")!=WEIGHT or sha256(out.parent/"flow-student-belief-hset-score-1977239"/"selected.pt")!=SHA:
        raise ValueError("checkpoints")
    net,p,heads=policies(out,base,info)
    head=heads["score"]
    records=[]
    for i,n in enumerate(run["names"]):
        x,a,src=read(out,data,n,run)
        file=out/"eval"/f"{i:04}.npz"
        if fetch(file,src) is None:
            init=[torch.as_tensor(q[None],device=p.device) for q in
                  (a["resume_posterior_samples"][...,-1],a["mask"],a["measurement"][...,0])]
            with torch.no_grad():
                b=acquire(net,head,torch.as_tensor(x[...,0],device=p.device),init,n,True)
            windows(b["y"],b["mask"])
            np.testing.assert_array_equal(b["y"],x[...,0]*b["mask"][:,None])
            if not all(np.isfinite(val).all() for val in b.values()):raise FloatingPointError(i)
            if i<128:
                source=ref if i<64 else out.parent/LONG
                meta=info if i<64 else read_json(source/"model_run.json")
                _,_,prior=read(source,data,n,meta,full=i>=64)
                act=fetch(artifact(source,"actions_score",n),digest([prior,{},"score"]))
                np.testing.assert_array_equal(act["mask"][:len(x)],b["mask"])
            commit_array(file,dict(**b,label=x[...,0]),source=src)
        records.append(dict(sha=sha256(file),frames=len(x)))
        if (i+1)%16==0:print("EXTRA_FM",i+1,flush=True)
    idx=dict(eval=records)
    atomic_json(out/"index.json",idx)
    atomic_json(out/"complete.json",dict(lock=digest(run),index=digest(idx)))
    print("EXTRA_OK",len(records),sum(q["frames"]-1 for q in records),flush=True)


if __name__=="__main__":
    out,data,checkpoint=map(Path,sys.argv[1:4])
    if sys.argv[4]=="cold":cold(out,data,checkpoint)
    elif sys.argv[4]=="fm":build(out,data)
    else:raise ValueError("phase")
