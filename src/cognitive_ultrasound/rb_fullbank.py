"""Append only missing F0/score states. No teacher, test, or reconstruction calls."""
import sys
from pathlib import Path
import numpy as np
from .recon_bank import (item,bank,sha256,bind,digest,read_json,atomic_json,WEIGHT,SHA,
                         fetch,commit_array,acquire,windows)
from .rb_tail import extend
from .rb_confirm import PREFIX,CACHE,EXTRA,plan
from .recon_bank import checked
from .fusion_eval import locked,SCORE,fingerprint
from .hybrid_contract import truth


def layout(full,dev,old,more):
    test=full[204:]+full[:104]
    if (len(set(full))!=500 or len(full)!=500 or dev!=full[104:204] or
        dev[:32]!=old["dev"] or test!=old["eval"]+more or len(old["eval"])!=96
        or set(full)&set(old["train"])):
        raise ValueError("cohort order or overlap")
    return dict(dev=dev,eval=test)


def inputs(out,data):
    root,meta,idx,seal=bank(out,CACHE)
    ext=out.parent/f"{PREFIX}extra-{EXTRA}"
    info,extra,rec=checked(ext)
    teacher,base,c,v=locked(out,data)
    ident,full,_=plan()
    names=layout(full,v["cases"],meta["groups"],info["names"])
    if (c["cohort"]!=ident or info["source"]!=meta["eval_source"] or info["f0"]!=WEIGHT
        or info["score"]!=SHA or len(extra["eval"])!=304 or meta["groups"]["train"]!=c["groups"]["train"]):
        raise ValueError("source drift")
    return (root,idx,ext,extra),names,teacher,base,v,seal,rec


def prefix(prior,part,i):
    root,index,ext,extra=prior
    if part=="dev" and i>=32:return None
    if part=="eval" and i>=96:return item(ext,extra,part,i-96)
    return item(root,index,part,i)


def combine(x,start,z,mask):
    if start is not None:
        np.testing.assert_array_equal(start["label"],x[:len(start["z"])])
        z=np.concatenate([start["z"],z])
        mask=np.concatenate([start["mask"],mask])
    if (z.shape!=(len(x),4,56,112) or z.dtype!=np.float32 or not np.isfinite(z).all()
        or mask.shape!=(len(x),112) or not np.isfinite(x).all()):
        raise ValueError("trajectory dimensions")
    y=x*mask[:,None]
    windows(y,mask)
    return dict(label=x,mask=mask,z=z,y=y)


def record(parent,prior,meta,idx,data,part,i):
    name=meta["names"][part][i]
    path=parent/part/f"{i:04}.npz"
    rec=idx[part][i]
    if sha256(path)!=rec["sha"] or fingerprint(data/"val"/name)!=meta["files"][name]:
        raise ValueError("source mismatch")
    x=truth(data,"development",name,64 if part=="dev" else 2**31-1)[...,0]
    if len(x)!=rec["frames"]:raise ValueError("length mismatch")
    with np.load(path,allow_pickle=False) as a:
        return combine(x,prefix(prior,part,i),a["z"],a["mask"])


def main(out,data):
    import torch
    with torch.no_grad():return build(out,data)


def build(out,data):
    import torch
    from .predict_run import source,configure,environment,StudentFlow,load
    from .hset_train import Strategy
    prior,names,teacher,base,v,seal,rec=inputs(out,data)
    score=out.parent/SCORE/"selected.pt"
    if sha256(score)!=SHA or sha256(base/"selected.pt")!=WEIGHT:raise ValueError("weights")
    lock=dict(revision=(out/"revision.txt").read_text().strip(),seal=seal,extra=rec,names=names,
        f0=WEIGHT,score=SHA,rng="online",dev_cap=64,eval_cap=None,particles=4,steps=2,
        files={n:fingerprint(data/"val"/n) for n in names["dev"]+names["eval"]})
    bind(out,lock)
    device=configure(False,3)
    atomic_json(out/"device.json",environment(device))
    if "A6000" not in torch.cuda.get_device_name():raise RuntimeError("match acquisition hardware")
    net=StudentFlow("a-large",stable=True)
    net.load_state_dict(load(base/"selected.pt")["model"])
    head=Strategy("score")
    head.load_state_dict(load(score))
    for h in (net,head):h.to(device).eval().requires_grad_(False)
    idx={}
    for part in ("dev","eval"):
        idx[part]=[]
        for i,n in enumerate(names[part]):
            path=out/part/f"{i:04}.npz"
            key=digest([lock,part,i,n])
            entry=fetch(path,key)
            old=prefix(prior,part,i)
            if old is None:
                frames,*init=source(teacher,v,data,n,True)
                x=frames[:64]
            else:
                frames=truth(data,"development",n,2**31-1)[...,0]
                x=frames[:64] if part=="dev" else frames
            if entry is None:
                if old is None:
                    a=acquire(net,head,torch.as_tensor(x,device=device),
                              [torch.as_tensor(t,device=device) for t in init],n,False)
                else:
                    a=extend(net,head,x,old,n,device)
                entry=dict(z=a["z"],mask=a["mask"])
                commit_array(path,entry,source=key)
            a=combine(x,old,**entry)
            if old is not None and i in (0,1,96,296):
                # Independent RNG replay starting with frozen post-cold state.
                check=extend(net,head,x,dict(z=old["z"][:1],mask=old["mask"][:1]),n,device)
                for k in ("mask","z"):np.testing.assert_array_equal(a[k][1:],check[k])
                print("VERIFIED",part,i,len(x),flush=True)
            idx[part].append(dict(sha=sha256(path),frames=len(x),full=len(frames),new=len(entry["z"])))
            if (i+1)%16==0:print("TRAJECTORY",part,i+1,flush=True)
        atomic_json(out/"index.json",idx)
    if (sum(q["full"] for group in idx.values() for q in group)!=84953 or
        sum(min(q["frames"],64)-1 for q in idx["eval"])!=25183):raise ValueError("val frame totals")
    for k,group in idx.items():
        print("COVERAGE",k,len(group),sum(q["frames"] for q in group),sum(q["new"] for q in group),flush=True)
    atomic_json(out/"complete.json",dict(lock=digest(lock),index=digest(idx)))
    print("MEM_BANK_OK",flush=True)


if __name__=="__main__":main(*map(Path,sys.argv[1:]))
