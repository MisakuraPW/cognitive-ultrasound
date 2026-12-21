"""Autonomous deployment without any diffusion initialization, history or next action."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch
from .rb_cold import Analytic,estimate,sparse_pair
from .rb_choose import (setup,bind,generator,tick,depth_grid,process_noise,packed,reveal,sequence,
    input_step,timing,periodic,table,raw,read_json,atomic_json,digest,sha256,report_bundle,TestBank)
from .rb_testbank import history,fingerprint
from .hybrid_contract import truth
from .rb_metrics import measure_frames
from .preparation.common import read_frames


def train_images(data,c):
    # Only raw training images. No posterior or score trajectory in the fitting path.
    fit=[]
    rng=np.random.default_rng(811)
    for name in c["groups"]["train"]:
        if fingerprint(data/"train"/name)!=c["files"][name]["file"]:raise ValueError("train")
        count=c["files"][name]["count"]
        start=int(rng.integers(max(1,count-63)))
        x=read_frames(dict(data_root=data),"train",name,min(64,count),start)[...,0]
        fit.append(x[rng.choice(len(x),16,replace=False)])
    if len(fit)!=1024:raise ValueError("train cohort")
    return np.stack(fit)


def case(group,bank,data,part,i,cap=None):
    if part=="test":
        name=bank.names[i]
        p=bank.p/"states"/f"{i:03}.npz"
        expected=bank.idx[i]["sha256"]
        fp=bank.c["files"][name]["file"]
        count=bank.c["files"][name]["count"]
    else:
        name=group.names[part][i]
        root,idx,ext,more=group.prior
        j=i
        if part=="dev" and i>=32:root,idx=group.parent,group.idx
        if part=="eval" and i>=96:root,idx,j=ext,more,i-96
        p=root/part/f"{j:04}.npz"
        expected=idx[part][j]["sha"]
        fp=group.meta["files"][name]
        count=group.idx[part][i]["full"]
    if sha256(p)!=expected or fingerprint(data/("test" if part=="test" else "val")/name)!=fp:
        raise ValueError("image or first-mask provenance")
    # Never access 'z', 'cold', or a saved proposed next action. Return only frame zero's mask.
    with np.load(p,allow_pickle=False) as f:m=f["mask"][0:1].copy()
    if m.dtype!=bool or m.shape!=(1,112) or m.sum()!=14:raise ValueError("first mask")
    n=min(count,cap) if cap else count
    x=truth(data,"test" if part=="test" else "development",name,n)[...,0]
    if len(x)!=n:raise ValueError("full sequence")
    return name,x,m


@torch.no_grad()
def serial(nets,init,method,mode,name,x,first,device):
    net,head,reader=nets
    x=torch.as_tensor(x,device=device)
    rng=generator(device,name,"online")
    # Consume the old cold draw only to preserve warm RNG offsets across all arms.
    torch.randn(1,2,56,112,device=device,generator=rng)
    cold=generator(device,name,"blind-start")
    grid=depth_grid(device)
    h,prev,w=None,None,[]
    masks,images,dt=[],[],[]
    begin=tick(device)
    for j in range(len(x)):
        now=tick(device)
        if j:m=head.plan(net,z)[0]
        elif mode=="grid":m=periodic("fixed",1,device)
        else:m=torch.as_tensor(first,device=device)
        host=m.cpu()
        ready=tick(device)
        obs=reveal(x[j:j+1],m)
        if j:z=head.assimilate(net,z,obs,m,process_noise(net,packed(net,z),rng),None)
        else:
            z=init(obs,m,cold,method)
            z0=z
        assimilated=tick(device)
        one,w,prev=input_step(w,prev,z,obs,m,grid)
        result,h=sequence(reader,one,h)
        end=tick(device)
        dt.append((ready-now,assimilated-ready,end-assimilated,end-now))
        images.append(result[0,0])
        masks.append(host[0])
    wall=tick(device)-begin
    m=torch.stack(masks).numpy()
    if not (m.sum(1)==14).all():raise ValueError("budget")
    dt=np.array(dt)
    stats=timing(dt,dt[0,1],wall)
    stats.update(cold_total_ms=dt[0,3]*1000,cold_init_ms=dt[0,1]*1000,
                 spread=float(z0.std(1,unbiased=False).mean()),fps=len(x)/wall,mask=raw(m[0]))
    return torch.stack(images).cpu().numpy(),m,stats


def measures(x,y,m):
    q=measure_frames(np.concatenate([x[:1],x]),np.concatenate([y[:1],y]),np.concatenate([m[:1],m]))
    if any(r["actual_lines"]!=14 or r["observed_max_error"]!=0 for r in q):raise ValueError("projection")
    a=dict(frames=len(y),lines=14,projection=0,temporal_mae=np.abs(np.diff(y-x,axis=0)).mean())
    for key in ("psnr","ssim","mae","unobserved_mae","mse"):
        v=np.array([r[key] for r in q])
        if not np.isfinite(v).all():raise ValueError("quality")
        for k,s in dict(first=slice(1),first8=slice(8),warm8=slice(1,9),all=slice(None),
                        warm=slice(1,None),tail=slice(-16,None)).items():
            a[k+"_"+key]=v[s].mean()
    return a


def assess(out,data,device,group,nets,lock,init,methods,extra):
    bank=TestBank(out,data)
    start=perf_counter()
    for part,n,frames in (("eval",400,67996),("test",500,88167)):
        rows=[]
        for i in range(n):
            path=out/part/f"{i:03}.json"
            key=digest([lock,part,i,bank.run["index"]])
            if not path.exists():
                name,x,m=case(group,bank,data,part,i)
                results=[]
                for method in methods:
                    for mode in ("same","grid"):
                        y,masks,t=serial(nets,init,method,mode,name,x,m,device)
                        if mode=="same":np.testing.assert_array_equal(masks[:1],m)
                        results.append(dict(case=i,method=method,mode=mode,**measures(x,y,masks),**t))
                atomic_json(path,dict(key=key,rows=results))
            r=read_json(path)
            if r["key"]!=key:raise ValueError("resume")
            rows.extend(r["rows"])
            if i<2 or (i+1)%10==0:print("COLD",part,i+1,round(perf_counter()-start,1),flush=True)
        for k in methods:
            for mode in ("same","grid"):
                q=[r for r in rows if r["method"]==k and r["mode"]==mode]
                if len(q)!=n or sum(r["frames"] for r in q)!=frames:raise ValueError("coverage")
        table(out/("val.csv" if part=="eval" else "test.csv"),rows)
    atomic_json(out/"run.json",dict(evaluation_s=perf_counter()-start,source=bank.run["index"]))
    report_bundle(out,["model_run.json","device.json","val.csv","test.csv","run.json",*extra])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("COLD_OK",methods,flush=True)


def setup_start(out,data,arm):
    device,group,nets,lock=setup(out,data,arm)
    c=history(out,data)[3]
    lock.update(train=digest(c["groups"]["train"]),data_seed=811,cold_seed="blind-start",
                timing="resident; mask to CPU, reveal, initialization and first readout included",
                first_mask="same and grid offset zero",cold_teacher=False)
    return device,group,nets,lock,c


def main(out,data):
    device,group,nets,lock,c=setup_start(out,data,"analytic")
    lock.update(ridge=.0025,jitter=.0001,interp_std=.12,depth_groups=8)
    bind(out,lock)
    from .preparation.common import atomic_npz
    p=out/"statistics.npz"
    if not p.exists():
        x=train_images(data,c)
        mu,cov=estimate((x[:,:,::2]+x[:,:,1::2])*.5)
        atomic_npz(p,mu=mu,cov=cov)
    with np.load(p,allow_pickle=False) as f:init=Analytic((f["mu"],f["cov"]),device)
    assess(out,data,device,group,nets,dict(lock,fit=sha256(p)),init,("interp","gauss"),())


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
