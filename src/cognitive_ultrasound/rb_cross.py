"""Frozen 500-video acquisition by readout factorial. No diffusion or selection on test."""
from pathlib import Path
import csv
import sys
from time import perf_counter
import numpy as np
import torch

from .rb_testbank import (history,checked,fetch,artifact,read_json,digest,sha256,raw,bind,
    atomic_json,table,report_bundle,PREFIX,READER,evaluate,frozen,Reader,load)
from .rb_choose import (setup,depth_grid,start,input_step,sequence,tick,process_noise,
    packed,reveal,periodic)
from .rb_lag import Lag,Observer
from .rb_test import TestBank,LOCKED
from .speedbench import measurements
from .hybrid_contract import official_seed
from .phase3_testcurve import split,MANIFEST

LAG="d24c285800e3273117c428eda35e30c5f37bce85dd9bdde815c52ec984331983"
METRICS=("psnr","ssim","unobserved_mae")
ROUTES=("native","score","jump","native16")


def load_rows(p,select=lambda r:True):
    receipt=read_json(p/"complete.json")
    for f in ("cases.csv","run.json","model_run.json"):
        if sha256(p/f)!=receipt["members"][f]:raise ValueError("receipt "+str(p))
    with (p/"cases.csv").open(encoding="utf-8-sig") as f:
        rows=[r for r in csv.DictReader(f) if select(r)]
    if [int(r["case"]) for r in rows]!=list(range(500)):raise ValueError("case order")
    return rows


def readers(out,bank,device):
    bw=Reader("bwmem")
    p,_=frozen(out,"bwmem",811,*LOCKED["bwmem",811])
    bw.load_state_dict(load(p))
    lag=Lag(1)
    lp=out.parent/f"{PREFIX}test-lag1-2027094"
    wp=out.parent/f"{PREFIX}test-locked-2027012"
    sources=dict(bf=load_rows(bank.p),bw=load_rows(wp,lambda r:r["arm"]=="bwmem" and r["seed"]=="811"),
                 lag=load_rows(lp))
    s=read_json(lp/"selected.json")
    config=read_json(lp/"model_run.json")
    if (s["sha"]!=LAG or sha256(lp/s["file"])!=LAG or s["signature"]!=digest(config)
        or config["lag"]!=1 or config["reader"]!=READER
        or any(read_json(folder/"run.json")["source"]!=bank.run["index"] for folder in (lp,wp))
        or not any(r["sha"]==sha256(p) for r in read_json(wp/"run.json")["weights"])):
        raise ValueError("reader provenance")
    lag.load_state_dict(load(lp/s["file"]))
    return bw.to(device).eval(),lag.to(device).eval(),sources


def mask16(out,c,names):
    lengths=[c["files"][n]["count"] for n in names]
    shards={}
    for b,indices in enumerate(split(lengths)):
        p=out.parent/f"phase3-testcurve-a6000-{b}-{2019674+b}"
        cfg=read_json(p/"protocol.json")
        if (cfg["source"]!=MANIFEST or cfg["names"]!=digest(names) or cfg["lengths"]!=lengths
            or cfg["device"]!="NVIDIA RTX A6000" or cfg["seed"]!=c["seed"] or cfg["cap"] is not None):
            raise ValueError("16/16 archive")
        for i in indices:shards[i]=(p/"cases"/f"{i:03}",digest(cfg))
    return shards


def extra_mask(shard,i,seed,m):
    p,proto=shard
    key=digest([proto,i,seed])
    cold=fetch(p/"cold.npz",key)
    np.testing.assert_array_equal(cold["mask"],m)
    return fetch(p/"s16_g16.npz",digest([key,sha256(p/"cold.npz"),16,16]))["masks"]


def validate(m,x,first):
    if (m.shape!=(len(x),112) or not np.isin(m,[0,1]).all() or
        not np.all(m.sum(1)==14) or not np.array_equal(m[0],first)):
        raise ValueError("mask")


def timeline(x,m,cold):
    q=measurements(x[0,...,None],cold[...,None],np.broadcast_to(m[0,None,:,None],(112,112,1)))
    observed=x.transpose(0,2,1)[m]
    return q,dict(mask=raw(m),zero_pixels=int((observed==0).sum()),
        cold_mismatch=int(np.count_nonzero((cold!=x[0])&m[0,None])),
        cold_abs=float(np.abs(cold-x[0])[:,m[0]].mean()))


def native_warm(q,first,n):
    return {k:(q[k]*n-first[k])/(n-1) for k in METRICS}


def from_archive(old,src,n,r,a,cold):
    path=artifact(old,"action","test",n)
    plan=fetch(path,src)
    np.testing.assert_array_equal(plan["bits"],np.packbits(a["mask"],axis=1))
    saved=fetch(artifact(old,"compact","test",n),digest([src,sha256(path)]))["frame"]
    x,m=a["label"],a["mask"]
    if saved.shape!=(len(x),4):raise ValueError("compact archive")
    first=timeline(x,m,cold)[0]
    np.testing.assert_allclose(saved[0],[first[k] for k in ("psnr","ssim","mae","unobserved_mae")],atol=1e-6)
    all_q=r["references"]["native"]["quality"]["all"]
    warm=native_warm(all_q,first,len(x))
    rows={route:{} for route in ("score","native")}
    for k,j in zip(METRICS,(0,1,3)):
        rows["score"]["all_"+k]=saved[:,j].mean()
        rows["score"]["warm_"+k]=saved[1:,j].mean()
        rows["native"]["all_"+k]=all_q[k]
        rows["native"]["warm_"+k]=warm[k]
    return rows


def sparse_step(history,y,m,grid):
    # BWmem consumes only W. No particle tensors, FM, or auxiliary acquisition history.
    low=(y[:,::2]+y[:,1::2])*.5
    hi=(y[:,::2]-y[:,1::2])*.5
    history=(history+[(low,hi,m[:,None].expand_as(low),torch.ones_like(low))])[-3:]
    w=[(torch.zeros_like(low),)*4]*(3-len(history))+history
    feat=torch.stack([f[j] for j in range(4) for f in w]+[grid],1)
    return dict(w=feat[:,None],obs=y[:,None],mask=m[:,None]),history


@torch.no_grad()
def bw_run(reader,x,first=None,forced=None):
    # None/None: self-contained, phase 5 in the cold frame, then 0,3,6,... .
    # Thus the first three acquisitions also cover the angular period.
    device=x.device
    grid=depth_grid(device)
    images,masks,dt=[],[],[]
    h,w=None,[]
    begin=tick(device)
    for t in range(len(x)):
        now=tick(device)
        if forced is not None:m=forced[t:t+1]
        elif t==0 and first is not None:m=first
        else:m=periodic("jump",t,device)
        masks.append(m.cpu()[0])
        ready=tick(device)
        y=reveal(x[t:t+1],m)
        one,w=sparse_step(w,y,m,grid)
        img,h=sequence(reader,one,h)
        images.append(img[0,0])
        dt.append([ready-now,tick(device)-now])
    wall=tick(device)-begin
    dt=np.array(dt)*1000
    stats={} if forced is not None else dict(first_ms=dt[0,1],warm_s=dt[1:,1].sum()/1000,
        steady_ms=dt[2:,1].mean(),p95_ms=np.quantile(dt[2:,1],.95),
        plan_ms=dt[2:,0].mean(),wall_s=wall)
    return torch.stack(images).cpu().numpy(),torch.stack(masks).numpy(),stats


@torch.no_grad()
def assimilate(nets,lag,a,n,x,m,check=False):
    net,head,reader=nets
    z,first,_,rng=start(a,n,x.device)
    if not torch.equal(first,m[:1]):raise ValueError("cold")
    obs=Observer(lag)
    grid=depth_grid(x.device)
    history,prev,h=[],None,None
    pred=[]
    for t,mask in enumerate(m.split(1)):
        y=reveal(x[t:t+1],mask)
        if t:z=head.assimilate(net,z,y,mask,process_noise(net,packed(net,z),rng),None)
        if check:np.testing.assert_array_equal(z[0].cpu().numpy(),a["z"][t])
        one,history,prev=input_step(history,prev,z,y,mask,grid)
        img,h=sequence(reader,one,h)
        obs(one,img,h)
        pred.append(img[0,0])
    immediate=torch.stack(pred).cpu().numpy()
    delayed=obs.output()
    np.testing.assert_array_equal(immediate[[0,-1]],delayed[[0,-1]])
    return immediate,delayed


def process(out,data,nets,readers_,bank,assets,shard,i,device):
    old,root,base,c,names,ref=assets
    n=names[i]
    x,teacher,cold,_,r,src=checked(root,base,c,data,n,ref)
    a,_=bank.case(i)
    x=x[...,0]
    np.testing.assert_array_equal(x,a["label"])
    first=cold["prediction"][...,0]
    native=teacher["native_mask"].astype(bool)
    dm=from_archive(old,src,n,r,a,first)
    bw,lag,sources=readers_
    routes=dict(native=native,score=a["mask"],jump=None,
        native16=extra_mask(shard,i,official_seed(c["seed"],n),native[0]).astype(bool))
    truth=torch.as_tensor(x,device=device)
    rows=[]
    for route,mask in routes.items():
        if route=="jump":
            y,mask,speed=bw_run(bw,truth,torch.as_tensor(native[:1],device=device))
        else:speed={}
        validate(mask,x,native[0])
        q,aux=timeline(x,mask,first)
        if route in dm:
            rows.append(dict(case=i,route=route,reader="dm50",frames=len(x),**aux,**dm[route]))
        if route=="score":
            for arm,records in sources.items():
                rec=records[i]
                if int(rec["frames"])!=len(x) or rec.get("mask",aux["mask"])!=aux["mask"]:
                    raise ValueError("score archive")
                fields={k:float(v) for k,v in rec.items() if k.startswith(("all_","warm_","lag1_","tail_","common_"))}
                if arm=="bf":np.testing.assert_allclose(float(rec["cold_psnr"]),q["psnr"] if not aux["cold_mismatch"]
                    else measurements(x[0,...,None],np.where(mask[0,None],x[0],first)[...,None],
                                      np.broadcast_to(mask[0,None,:,None],(112,112,1)))["psnr"],atol=1e-5)
                rows.append(dict(case=i,route=route,reader=arm,frames=len(x),**aux,**fields))
            if i>=2:continue
        m=torch.as_tensor(mask,device=device)
        if route!="jump":
            y,mm,_=bw_run(bw,truth,forced=m)
            np.testing.assert_array_equal(mm,mask)
        bf,delayed=assimilate(nets,lag,a,n,truth,m,check=route=="score")
        for arm,img in zip(("bw","bf","lag"),(y,bf,delayed)):
            metrics=evaluate(x,img,mask,first)
            if route=="score":
                np.testing.assert_allclose(metrics["all_psnr"],float(sources[arm][i]["all_psnr"]),atol=2e-4)
                continue
            rows.append(dict(case=i,route=route,reader=arm,**aux,**metrics,**(speed if arm=="bw" else {})))
    y,m,speed=bw_run(bw,truth)
    np.testing.assert_array_equal(m[1:],mask_jump(len(x)))
    rows.append(dict(case=i,route="jump_self",reader="bw",mask=raw(m),
                     **evaluate(x,y,m,y[0]),**speed))
    # Compare identical historical first image across the four cells, also keep
    # strict projection on the first frame as the readers' original "all" metric.
    for row in rows:
        if row["route"]=="jump_self":continue
        for k in METRICS:
            row["shared_"+k]=(q[k]+(len(x)-1)*row["warm_"+k])/len(x)
    return rows


def mask_jump(n):
    return np.arange(112)[None]%8==3*np.arange(n-1)[:,None]%8


def effects(y):
    # Native DM, score DM, native BF, score BF.
    a,b,c,d=y
    return dict(acquire_dm=b-a,acquire_bf=d-c,read_native=c-a,read_score=d-b,
                interaction=(d-c)-(b-a),total=d-a,
                acquire_average=((b-a)+(d-c))/2,read_average=((c-a)+(d-b))/2)


def summarize(rows):
    groups={}
    for r in rows:groups.setdefault((r["route"],r["reader"]),[]).append(r)
    if len(groups)!=15:raise ValueError("arm count")
    for g in groups.values():
        if [r["case"] for r in g]!=list(range(500)) or sum(r["frames"] for r in g)!=88167:
            raise ValueError("case coverage")
    index=np.random.default_rng(811).integers(0,500,size=(5000,500))
    pairs=[]
    for seg in ("shared","all","warm","lag1"):
        for k in METRICS:
            field=f"{seg}_{k}"
            z={p:np.array([r[field] for r in g]) for p,g in groups.items() if field in g[0]}
            delta={} if seg=="lag1" else effects([z[t,r] for r in ("dm50","bf") for t in ("native","score")])
            for t in ROUTES:
                delta[t+"_bf_minus_bw"]=z[t,"bf"]-z[t,"bw"]
                delta[t+"_lag_minus_bf"]=z[t,"lag"]-z[t,"bf"]
            for r in ("bw","bf","lag"):
                delta[r+"_score_minus_jump"]=z["score",r]-z["jump",r]
                delta[r+"_score_minus_native"]=z["score",r]-z["native",r]
            if seg!="shared":delta["self_minus_shared_bw"]=z["jump_self","bw"]-z["jump","bw"]
            for key,d in delta.items():
                if not np.isfinite(d).all():raise ValueError("nonfinite")
                lo,hi=np.quantile(d[index].mean(1),[.025,.975])
                pairs.append(dict(metric=field,contrast=key,mean=d.mean(),lo=lo,hi=hi,
                    positive=int((d>0).sum()),p05=np.quantile(d,.05),p95=np.quantile(d,.95)))
    return pairs


def main(out,data):
    t=perf_counter()
    device,_,nets,lock=setup(out,data,"cross")
    bank=TestBank(out,data)
    assets=history(out,data)
    shards=mask16(out,assets[3],bank.names)
    mods=readers(out,bank,device)
    lock.update(rules=list(ROUTES),lag=LAG,bw=LOCKED["bwmem",811][1],index=bank.run["index"],
                shared_cold=True,curve=digest([v[1] for v in shards.values()]),
                timing="jump BW only, resident input, mask to host, through GPU projected image",
                self_first_phase=5,reference="1978859 original projection; strict observed columns for readers")
    bind(out,lock)
    rows=[]
    for i in range(500):
        p=out/"cases"/f"{i:03}.json"
        sig=digest([lock,bank.idx[i],i])
        if not p.exists():
            q=process(out,data,nets,mods,bank,assets,shards[i],i,device)
            atomic_json(p,dict(sig=sig,rows=q))
        d=read_json(p)
        if d["sig"]!=sig:raise ValueError("resume")
        rows.extend(d["rows"])
        if i<2 or (i+1)%10==0:print("CROSS",i+1,round(perf_counter()-t,2),flush=True)
    table(out/"pairs.csv",summarize(rows))
    table(out/"cases.csv",rows)
    atomic_json(out/"run.json",dict(wall_s=perf_counter()-t,source=bank.run["index"],rows=len(rows)))
    report_bundle(out,["model_run.json","device.json","cases.csv","pairs.csv","run.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("CROSS_OK",len(rows),flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
