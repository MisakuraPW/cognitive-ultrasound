"""Matched NullFlow W / W+FM fits, dev lock and one full causal evaluation."""
from pathlib import Path
from time import perf_counter as clock
import sys
import torch
from .rb_memory import (Reader,CLIP,BATCH,configure,environment,data_for,training,
    checked,TAIL,fit,digest,load,infer,sections)
from .rb_cohort import Cohort,lock_run,finish,PREFIX,read_json,sha256,atomic_json

SEED=811
LIMIT=24
WAIT=5


def main(out,data,arm):
    if arm not in ("nw","nfm"):raise ValueError(arm)
    start=clock()
    group=Cohort(out,data)
    tail=out.parent/f"{PREFIX}tail-{TAIL}"
    source,records,receipt=checked(tail)
    if (source["seal"]!=group.meta["seal"] or source["cap"]!=64 or len(records)!=1024
        or len(group.idx["dev"])!=100 or group.meta["dev_cap"]!=64
        or group.meta["eval_cap"] is not None):
        raise ValueError("training split")
    device=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("card")
    torch.manual_seed(SEED)
    net=Reader(arm).to(device)
    lock=dict(arm=arm,seed=SEED,extension=receipt,clip=CLIP,batch=BATCH,
              epochs=LIMIT,first=1,patience=WAIT,delta=.01,clips_per_case=2,
              params=sum(p.numel() for p in net.parameters()),samples=[1,4],
              selection="single sample warm PSNR, mean over 100 development videos, first 64 frames",
              loss="projected null flow JVP (v,0,1); unobserved pixels only")
    sig=lock_run(out,**lock)
    atomic_json(out/"device.json",environment(device))
    if not (out/"selected.json").exists():
        raw=training(group.prior,tail,source,records)
        dev=[data_for(group.case(i,"dev")) for i in range(100)]
        fit(out,net,read_json(out/"model_run.json"),device,raw,dev,first=1,limit=LIMIT,wait=WAIT)
        del dev,raw
    sel=read_json(out/"selected.json")
    if sel["signature"]!=sig or sha256(out/sel["file"])!=sel["sha"]:raise ValueError("selection")
    net.load_state_dict(load(out/sel["file"]))
    net.eval()
    arms=[arm,arm+"_mean4"]
    rows=[]
    t0=clock()
    for i in range(400):
        p=out/"cases"/f"{i:03}.json"
        identity=digest([sel,i,group.idx["eval"][i]])
        if not p.exists():
            a=group.case(i)
            pred,times=infer(net,data_for(a),device,i,timing=True,all_samples=True)
            values=[]
            for j,name in enumerate(arms):
                dt=times[:,j]
                values.extend(dict(case=i,arm=name,frames=len(dt),nfe=[1,4][j],first_warm_ms=1000*dt[1],**q)
                    for q in sections(a["label"],pred[:,j],a["mask"],a["z"],dt))
            atomic_json(p,dict(identity=identity,rows=values))
        rec=read_json(p)
        if identity!=rec["identity"]:raise ValueError("resume")
        rows.extend(rec["rows"])
        if i<2 or (i+1)%16==0:print("NULL_EVAL",i+1,flush=True)
    atomic_json(out/"cost.json",dict(eval_s=clock()-t0,peak=torch.cuda.max_memory_allocated()))
    finish(out,rows,arms,clock()-start,["selected.json","curve.csv","dev100.csv","cost.json"])


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
