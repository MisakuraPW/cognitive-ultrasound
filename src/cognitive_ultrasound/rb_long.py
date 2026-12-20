"""Same-budget 64-frame exposure experiment. Never fit on the 400 evaluation videos."""
from pathlib import Path
import sys
from time import perf_counter as clock
import numpy as np
import torch

from .rb_train import (SEED,BATCH,CLIP,Reader,fit,data_for,infer,configure,load,environment,
                       atomic_json,read_json,table,bank,item,sha256,digest,bind,report_bundle,metrics)
from .rb_confirm import PREFIX,CACHE,EXTRA,clocks,plan,expansion,SHA,WEIGHT
from .recon_bank import windows

TAIL=2016847
ARMS=("b1","b2","b2i","b2d","b2u","bwmem","bfmem")
EPOCHS=24
PATIENCE=5


def joined(a,b):
    v={k:np.concatenate([a[k],b[k]]) for k in ("label","mask","z")}
    if not len(a["z"])==24 or len(v["z"])>64 or not np.isfinite(v["z"]).all():
        raise ValueError("prefix or continuation")
    v["y"]=v["label"]*v["mask"][:,None]
    np.testing.assert_array_equal(v["y"][:24],a["y"])
    windows(v["y"],v["mask"])
    return v


def checked(p):
    meta=read_json(p/"model_run.json")
    idx=read_json(p/"index.json")
    rec=read_json(p/"complete.json")
    if rec!=dict(lock=digest(meta),index=digest(idx)):raise ValueError("archive")
    return meta,idx,rec


def main(out,arm):
    if arm not in ARMS:raise ValueError("arm")
    start=clock()
    root,meta,index,seal=bank(out,CACHE)
    tail=out.parent/f"{PREFIX}tail-{TAIL}"
    ext=out.parent/f"{PREFIX}extra-{EXTRA}"
    source,records,receipt=checked(tail)
    info,extra,valid=checked(ext)
    _,full,_=plan()
    names=expansion(full,meta["groups"]["eval"],full[104:204])
    if (source["seal"]!=seal or source["cap"]!=64 or len(records)!=1024 or
        info["names"]!=names or info["source"]!=meta["eval_source"] or info["score"]!=SHA or
        info["f0"]!=WEIGHT or len(extra["eval"])!=304 or set(names)&set(meta["groups"]["dev"])):
        raise ValueError("cohort")
    def extend(i,a):
        p=tail/"tail"/f"{i:04}.npz"
        if sha256(p)!=records[i]["sha"] or read_json(p.with_suffix(".json"))["source"]!=digest([source,index["train"][i]]):
            raise ValueError("training data")
        with np.load(p,allow_pickle=False) as f:return joined(a,f)

    device=configure(False,3)
    torch.manual_seed(SEED)
    net=Reader(arm).to(device)
    lock=dict(revision=(out/"revision.txt").read_text().strip(),arm=arm,seal=seal,
              extension=receipt,evaluation=valid,seed=SEED,train_from="common initialization",
              epochs=EPOCHS,clips_per_case=2,clip=CLIP,batch=BATCH,patience=PATIENCE,delta=.01,
              selection="32 development videos warm PSNR",params=sum(p.numel() for p in net.parameters()))
    bind(out,lock)
    atomic_json(out/"device.json",environment(device))
    if not (out/"selected.json").exists():
        fit(out,net,root,index,device,digest(lock),extension=extend,epochs=EPOCHS,patience=PATIENCE)
    sel=read_json(out/"selected.json")
    if sel["signature"]!=digest(lock) or sha256(out/sel["file"])!=sel["sha"]:raise ValueError("selection")
    net.load_state_dict(load(out/sel["file"]))
    net.eval()
    rows=[]
    for i in range(400):
        p,idx,j=(root,index,i) if i<96 else (ext,extra,i-96)
        sig=digest([sel,i,idx["eval"][j]])
        dest=out/"cases"/f"{i:03}.json"
        if not dest.exists():
            a=item(p,idx,"eval",j)
            pred,dt=infer(net,data_for(a),device,i,timing=True)
            y=pred[:,0]
            np.testing.assert_array_equal(y*a["mask"][:,None],a["y"])
            row=dict(case=i,arm=arm,warm=len(y)-1,**metrics(a["label"],y,a["mask"],a["z"]),
                     **clocks(dt[:,0],len(y),False),acquisition_s=float(a["online_s"]),
                     action_ms=a["action_ms"][1:].mean())
            atomic_json(dest,dict(signature=sig,row=row))
        rec=read_json(dest)
        if rec["signature"]!=sig:raise ValueError("resume")
        rows.append(rec["row"])
        if (i+1)%16==0:print("LONG",arm,i+1,flush=True)
    if sum(r["warm"] for r in rows[:96])!=6031:raise ValueError("primary")
    table(out/"cases.csv",rows)
    atomic_json(out/"run.json",dict(wall_s=clock()-start,peak=torch.cuda.max_memory_allocated()))
    report_bundle(out,["device.json","model_run.json","curve.csv","selected.json","cases.csv","run.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("LONG_OK",arm,len(rows),flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2])
