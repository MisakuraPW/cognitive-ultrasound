"""Per-frame eager equivalence and two independent, synchronized CUDA Graph passes."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from .rb_dual_online import OnlineDual
from .rb_matched import (cohort,configure,environment,read_json,atomic_json,table,digest,load,
    sha256,bind,PREFIX,video,raw,stream,fingerprint,frozen,Dual,tick)
from .rb_online_check import archive
from .rb_testbank import report_bundle


def samples(api,x,name,delay,audit=None):
    d=api.d
    masks,images,backs,times=[],[],[],[]
    start=tick(d)
    api.reset(name,delay)
    for t in range(len(x)):
        a=start if not t else tick(d)
        ix=api.plan()
        b=tick(d)
        v=x[t].index_select(1,ix.to(d)).T.contiguous()
        y,u=api.receive(ix,v)
        e=tick(d)
        if audit is not None:audit(api.z,api.s)
        masks.append(ix)
        images.append(y)
        if (u is not None)!=(delay and t>=2):raise ValueError("lag boundary")
        if u is not None:backs.append(u)
        times.append([(b-a)*1000,(e-a)*1000])
    wall=tick(d)-start
    mask=torch.zeros(len(x),112,dtype=torch.bool).scatter_(1,torch.stack(masks),True)
    late=torch.stack([images[0],*backs,images[-1]]) if delay else None
    return mask.numpy(),torch.stack(images),late,np.asarray(times),wall


def trace(store):
    def keep(z,s):
        store.append(tuple(v.detach().clone() for v in ((s.h,) if z is None else (s.h,z,s.mu))))
    return keep


def err(x,y):
    if x.shape!=y.shape:raise ValueError("shape")
    val=float((x-y).abs().max())
    if not np.isfinite(val) or val>1.e-6:raise ValueError(("state drift",val))
    return val


def check(api,x,name,models,old,i):
    d=x.device
    a,b=[],[]
    m,y,u,*_=stream(x,name,api.arm,models,api.reader,True,trace(a))
    if (int(old["case"])!=i or int(old["frames"])!=len(x) or raw(m)!=old["mask"]
        or int(old["lines"])!=14 or float(old["projection"])!=0):raise ValueError("historical case")
    y,u=torch.as_tensor(y,device=d),torch.as_tensor(u,device=d)
    mask=torch.as_tensor(m,device=d)
    for p,tag in ((y,""),(u,"late_")):
        if not torch.equal(p.transpose(1,2)[mask],x.transpose(1,2)[mask]):raise ValueError("projection")
        diff=p.double()-x.double()
        db=10*torch.log10(4/diff.square().mean((1,2)).clamp_min(1.e-12))
        if abs(float(db.mean())-float(old[tag+"all_psnr"]))>1.e-5:raise ValueError("PSNR mismatch")
    r=samples(api,x,name,True,trace(b))
    np.testing.assert_array_equal(r[0],m)
    results={key:err(torch.cat(v),torch.cat(w)) for key,v,w in zip(("h","z","mu"),zip(*a),zip(*b))}
    del a,b
    results.update(image=err(r[1],y),late=err(r[2],u))
    if results["image"]!=0:raise ValueError("immediate output drift")
    summary=[]
    times={}
    for delay in (bool(i%2),not bool(i%2)):
        pm,py,pu,dt,wall=samples(api,x,name,delay)
        np.testing.assert_array_equal(pm,m)
        if not torch.equal(py,y):raise ValueError("changed action path")
        if delay:err(pu,u)
        mode="late" if delay else "now"
        times[mode]=dict(dt=dt.tolist(),wall=wall)
        tag="late_" if delay else ""
        fields={k:float(old[tag+k]) for k in ("all_psnr","all_ssim","all_mae","all_unobserved_mae",
                        "all_temporal_mae","warm_psnr","lag1_psnr","tail_psnr")}
        summary.append(dict(mode=mode,wait_frames=int(delay),case=i,frames=len(x),mask=raw(m),lines=14,projection=0,
            wall_s=wall,cold_ms=dt[0,1],first_warm_ms=dt[1,1],steady_ms=dt[2:,1].mean(),
            decision_ms=dt[2:,0].mean(),**fields,**results))
    return dict(rows=summary,times=times)


def summarize(cases,adaptive,modes=("now","late")):
    rows=[]
    for mode in modes:
        times=[c["times"][mode] for c in cases]
        dt=[np.array(t["dt"]) for t in times]
        wall=np.array([t["wall"] for t in times])
        steady=np.concatenate([t[2:] for t in dt])
        n=sum(map(len,dt))
        if any(len(t)<3 for t in dt) or not np.isfinite(steady).all():raise ValueError("timing")
        def add(key,v):
            rows.append(dict(mode=mode,wait_frames=int(mode=="late"),metric=key,n=len(v),mean=np.mean(v),p50=np.median(v),
                p95=np.quantile(v,.95),p99=np.quantile(v,.99),maximum=np.max(v),fps=n/wall.sum()))
        add("cold_ms",[t[0,1] for t in dt])
        add("first_warm_ms",[t[1,1] for t in dt])
        add("decision_ms",steady[:,0])
        add("steady_ms",steady[:,1])
        add("update_read_ms",steady[:,1]-steady[:,0])
        add("wall_s",wall)
        if adaptive:
            first,step=adaptive if isinstance(adaptive,tuple) else (8,16)
            reorganize=np.concatenate([t[first::step] for t in dt])
            add("reorder_decision_ms",reorganize[:,0])
            add("reorder_total_ms",reorganize[:,1])
    return rows


def main(out,data,arm,parent):
    d=configure(False,3)
    start=tick(d)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("card")
    atomic_json(out/"device.json",environment(d))
    source=out.parent/(PREFIX+f"matched-{arm}-{parent}")
    archive_sha=archive(source)
    sel=read_json(source/"selected.json")
    cfg=read_json(source/"model_run.json")
    identity,groups=cohort()
    if (cfg["arm"]!=arm or cfg["seed"]!=811 or cfg["cohort"]!=identity or digest(groups)!=cfg["groups"]
        or sel["signature"]!=digest(cfg) or sha256(source/sel["file"])!=sel["sha"]):raise ValueError("checkpoint")
    with (source/"cases.csv").open(encoding="utf-8-sig") as f:old=list(csv.DictReader(f))
    names=groups["test"]
    if len(old)!=500 or sum(int(r["frames"]) for r in old)!=88167:raise ValueError("test500")
    sources={part:[fingerprint(data/("val" if part=="dev" else part)/n) for n in batch]
             for part,batch in groups.items()}
    if digest(sources)!=cfg["inputs"]:raise ValueError("data changed")
    t=tick(d)
    models,hashes=frozen(out.parent,arm,d)
    if cfg["weights"]!=hashes:raise ValueError("policy changed")
    reader=Dual("w" if arm.endswith("w") else "predict")
    reader.load_state_dict(load(source/sel["file"]))
    reader.to(d).eval().requires_grad_(False)
    loaded=tick(d)-t
    lock=dict(revision=(out/"revision.txt").read_text().strip(),source_revision=cfg["revision"],
        arm=arm,storage="resident GPU samples and owned images; host mask and sorted indices",
        timing="separate graph passes, synchronized plan and end; no disk/display/physical scan",
        device=torch.cuda.get_device_name(),protocol="sparse-stream-v1",cold_cache=False,
        cold="reset through first image including phase 0 scan and actual initialization",
        wait_frames={"now":0,"late":1},boundaries="immediate first and last",
        unavailable=["physical scan time","display refresh","host display copy"],
        source=parent,archive=archive_sha,weights=hashes,epoch=sel["epoch"],reader=sel["sha"],
        test=digest(names),precision="FP32",reorder="t=8+16j for last and spread")
    bind(out,lock)
    api=OnlineDual(arm,models,reader,d)
    t=tick(d)
    samples(api,torch.zeros(12,112,112,device=d),"warm",True)
    atomic_json(out/"startup.json",dict(load_s=loaded,capture_s=api.capture_s,warmup_s=tick(d)-t))
    cases=[]
    for i,n in enumerate(names):
        dest=out/"cases"/f"{i:03}.json"
        sig=digest([lock,n,i,old[i]])
        if not dest.exists():
            x=video(data,"test",n,d)
            result=check(api,x,n,models,old[i],i)
            atomic_json(dest,dict(sig=sig,**result))
        v=read_json(dest)
        if v["sig"]!=sig or any(len(t["dt"])!=int(old[i]["frames"]) for t in v["times"].values()):
            raise ValueError("case identity")
        cases.append(v)
        if i<2 or (i+1)%25==0:print("DUAL_RT",arm,i+1,round(tick(d)-start,1),flush=True)
    rows=[r for c in cases for r in c["rows"]]
    summary=summarize(cases,api.adaptive)
    table(out/"cases.csv",rows)
    table(out/"summary.csv",summary)
    fields=("all_psnr","all_ssim","all_mae","all_unobserved_mae","all_temporal_mae","lag1_psnr","tail_psnr")
    quality={mode:{k:np.mean([r[k] for r in rows if r["mode"]==mode]) for k in fields} for mode in ("now","late")}
    atomic_json(out/"run.json",dict(quality=quality,wall_s=tick(d)-start,matches=len(cases),
        device=torch.cuda.get_device_name(),precision="FP32",wait_frames={"now":0,"late":1},
        peak_bytes=torch.cuda.max_memory_allocated(),exact=sum(max(r.get(k,0) for k in
           ("h","z","mu","image","late"))==0 for r in rows[::2])))
    report_bundle(out,["model_run.json","device.json","run.json","startup.json","cases.csv","summary.csv"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("DUAL_RT_OK",arm,500,88167,flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
