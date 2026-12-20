"""Locked extension only. Reuse every primary row; do not select on pooled results."""
import sys,csv
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from .recon_bank import (item,read,bind,digest,atomic_json,read_json,sha256,bank,SHA,WEIGHT)
from .predict_report import table,report_bundle
from .rb_metrics import metrics
from .rb_diffusion import ARMS,kernel,replay,SingleReplay
from .cross_lock import plan
from .rb_expand import expansion

CACHE=2016377
EXTRA=2016504
JOBS=dict(b1=2016437,b2=2016442,b2u=2016443,bs=2016444,bset=2016445,
          nw=2016446,nfm=2016447,bwmem=2016448,bfmem=2016449,diff=2016506)
PREFIX="flow-student-belief-rb-"
FAMILIES=dict(xb=("b1","b2","b2u","bs","bset"),xm=("bwmem","bfmem"),
              xn=("nw","nfm"),xa=("diff",))
PAIRS=dict(xb=[("b2","b1"),("b2u","b2"),("bs","b2u"),("bset","bs"),("bset","b1")],
           xm=[("bfmem","bwmem"),("bfmem","bs"),("bwmem","b1")],
           xn=[("nfm","nw"),("nfm_mean4","nw_mean4"),("nfm_mean4","nfm"),("nw_mean4","nw")],
           xa=[(a,"dps8") for a in ARMS]+[("project_mean8","projection8"),("dps16","dps8")])
KEYS=("psnr","ssim","unobserved_mae","mae","low_mae","detail_mae","temporal_mae","late_psnr")
STRATA=dict(primary96=range(96),additional200=range(96,296),early104=range(296,400),
            new304=range(96,400),main296=range(296),pooled400=range(400))


def parent(out,arm):
    return out.parent/f"{PREFIX}{arm}-{CACHE}-{JOBS[arm]}"


def pair(rows,comparisons):
    by={(int(r["case"]),r["arm"]):r for r in rows}
    if len(by)!=len(rows):raise ValueError("duplicate case")
    results=[]
    for cohort,ids in STRATA.items():
        draw=np.random.default_rng(899).integers(len(ids),size=(3000,len(ids)))
        for a,b in comparisons:
            for k in KEYS:
                d=np.array([float(by[i,a][k])-float(by[i,b][k]) for i in ids])
                if not np.isfinite(d).all():raise ValueError("invalid output")
                lo,hi=np.quantile(d[draw].mean(1),[.025,.975])
                direction=1 if k in ("psnr","ssim","late_psnr") else -1
                results.append(dict(cohort=cohort,a=a,b=b,metric=k,n=len(ids),delta=d.mean(),
                    lo=lo,hi=hi,wins=int((direction*d>0).sum()),tail=np.quantile(d,.05 if direction>0 else .95)))
    return results


def verified(out,group):
    root=out.parent/f"{PREFIX}extra-{EXTRA}"
    run=read_json(root/"model_run.json")
    idx=read_json(root/"index.json")
    seal=read_json(root/"complete.json")
    if seal!=dict(lock=digest(run),index=digest(idx)):raise ValueError("extra signature")
    _,meta,first,prior=bank(out,CACHE)
    _,full,_=plan()
    names=expansion(full,meta["groups"]["eval"],full[104:204])
    if (run["names"]!=names or run["source"]!=meta["eval_source"] or run["f0"]!=WEIGHT
        or run["score"]!=SHA or len(idx["eval"])!=304 or set(names)&set(meta["groups"]["dev"])):
        raise ValueError("population")
    source={}
    rows=[]
    for a in FAMILIES[group]:
        job=parent(out,a)
        rec=read_json(job/"complete.json")
        if rec["sha256"]!=sha256(job/"analysis.tar.gz"):raise ValueError("archive")
        for f in ("model_run.json","cases.csv")+(("selected.json",) if a!="diff" else ()):
            if sha256(job/f)!=rec["members"][f]:raise ValueError("file")
        lock=read_json(job/"model_run.json")
        if lock["seal"]!=prior:raise ValueError("bank")
        if a!="diff":
            sel=read_json(job/"selected.json")
            if lock["arm"]!=a or sel["signature"]!=digest(lock) or sha256(job/sel["file"])!=sel["sha"]:
                raise ValueError("selection")
        source[a]=rec["sha256"]
        with (job/"cases.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                i=int(r["case"])
                if not 0<=i<96 or int(r["warm"])!=first["eval"][i]["frames"]-1:raise ValueError("primary")
                rows.append(dict(r,stratum="primary96"))
    return root,run,idx,dict(extra=seal,primary=prior,source=source,group=group,
            revision=(out/"revision.txt").read_text().strip()),rows


def torch_backend(out,group):
    from .rb_train import Reader,load,configure,infer,data_for,environment
    device=configure(False,3)
    nets={}
    for arm in FAMILIES[group]:
        job=parent(out,arm)
        net=Reader(arm)
        net.load_state_dict(load(job/read_json(job/"selected.json")["file"]))
        nets[arm]=net.to(device).eval()
    def run(i,a,cold):
        v=data_for(a)
        for arm,net in nets.items():
            start=clock()
            outputs,dt=infer(net,v,device,i,all_samples=True,timing=True)
            elapsed=clock()-start
            for j in range(outputs.shape[1]):
                yield arm+("_mean4" if j else ""),outputs[:,j],dt[:,j],dict(nfe=4 if j else 1,
                    backward=0,readout_wall_all_s=elapsed)
    return run,environment(device)


def diffusion(checkpoint,info):
    if {p.relative_to(checkpoint).as_posix():sha256(p) for p in checkpoint.rglob("*") if p.is_file()}!=info["official"]:
        raise ValueError("official")
    engines={k:SingleReplay(checkpoint,k) for k in (8,16)}
    kernels={arm:kernel(engines[8],arm) for arm in ARMS}
    def run(i,a,cold):
        for k in engines:
            r=engines[k].run(cold,a["mask"],a["y"][...,None])
            if k==8:keys=r["particle_keys"]
            else:np.testing.assert_array_equal(keys,r["particle_keys"])
            yield f"dps{k}",r["windows"][...,-1],r["step_s"],dict(nfe=k,backward=k)
        for arm in ARMS:
            img,dt=replay((arm,kernels[arm]),a,cold,keys)
            yield arm,img,dt,dict(nfe=8,backward=0 if arm.startswith("proj") else 8)
    return run,dict(device=engines[8].jax.devices()[0].device_kind)


def clocks(dt,n,diff):
    warm=dt if diff else dt[1:]
    if len(warm)!=n-1 or n<3:raise ValueError("frame timing")
    return dict(first_ms=warm[0]*1000,steady_ms=warm[1:].mean()*1000,
                p95_ms=np.quantile(warm[1:],.95)*1000,warm_s=warm.sum())


def main(out,data,checkpoint,group):
    start=clock()
    root,info,index,lock,rows=verified(out,group)
    bind(out,lock)
    run,device=diffusion(checkpoint,info) if group=="xa" else torch_backend(out,group)
    atomic_json(out/"device.json",device)
    for j,n in enumerate(info["names"]):
        i=96+j
        dest=out/"cases"/f"{i:03}.json"
        signature=digest([lock,i,index["eval"][j]])
        if not dest.exists():
            a=item(root,index,"eval",j)
            x,cold,_=read(root,data,n,info)
            np.testing.assert_array_equal(x[...,0],a["label"])
            values=[]
            for arm,img,dt,extra in run(i,a,cold):
                img=np.where(a["mask"][:,None],a["y"],img)
                cost=a["neutral_ms"].sum()/1000 if arm=="response8" else 0
                tm=clocks(dt,len(img),group=="xa")
                values.append(dict(case=i,arm=arm,stratum="additional200" if i<296 else "early104",
                    warm=len(img)-1,**metrics(a["label"],img,a["mask"],a["z"]),
                    cold_s=float(cold["seconds"]),action_ms=a["action_ms"][1:].mean(),
                    acquisition_s=float(a["online_s"]),extra_s=cost,**tm,
                    serial_estimate_s=float(a["online_s"])+cost+tm["warm_s"],**extra))
            atomic_json(dest,dict(signature=signature,rows=values))
        record=read_json(dest)
        if record["signature"]!=signature:raise ValueError("resume")
        rows+=record["rows"]
        if j==0 or (j+1)%16==0:print("EXTENSION",group,j+1,round(clock()-start,2),flush=True)
    table(out/"cases.csv",rows)
    table(out/"pairs.csv",pair(rows,PAIRS[group][:1] if group=="xm" else PAIRS[group]))
    atomic_json(out/"run.json",dict(wall_s=clock()-start))
    report_bundle(out,["cases.csv","pairs.csv","run.json","device.json","model_run.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("EXTENSION_OK",group,len(rows),flush=True)


if __name__=="__main__":main(*map(Path,sys.argv[1:4]),sys.argv[4])
