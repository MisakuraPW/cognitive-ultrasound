"""End-to-end measurement-only benchmark. Old checkpoints verified, no saved patient states."""
import csv
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from .rb_online import SparseOnline,WEIGHTS,weights
from .rb_lag import Observer
from .rb_testbank import (PREFIX,read_json,digest,sha256,atomic_json,table,report_bundle,bind,
    frames_for,raw,configure,environment,fingerprint,evaluate)
from .rb_choose import tick,depth_grid,input_step,sequence,generator,process_noise,packed,reveal,periodic
from .belief_lock import TEACHER


def archive(folder):
    rec=read_json(folder/"complete.json")
    if (rec!=read_json(folder/"analysis_receipt.json") or
        sha256(folder/"analysis.tar.gz")!=rec["sha256"] or
        any(sha256(folder/k)!=v for k,v in rec["members"].items())):
        raise ValueError("unverified archive "+folder.name)
    return rec["sha256"]


def assets(out):
    root=out.parent
    c=read_json(root/"flow-student-1024-teacher-1937651"/"manifest.json")
    if digest(c)!=TEACHER:raise ValueError("test listing")
    paths={"f0.pt":root/"flow-student-1024-a-large-1937651-1937654"/"selected.pt",
           "score.pt":root/"flow-student-belief-hset-score-1977239"/"selected.pt"}
    archives={}
    for filename,source in (("reader.pt","mem-bfmem-811-2017792"),("lag.pt","test-lag1-2027094"),
                            ("flow.pt","cold-flow-2027840")):
        p=root/(PREFIX+source)
        sel=read_json(p/"selected.json")
        if filename=="flow.pt":
            archives[source]=archive(p)
            cfg=read_json(p/"model_run.json")
            if (cfg["cold_teacher"] or cfg["reader"]!=WEIGHTS["reader.pt"] or cfg["nfe"]!=4
                or cfg["score"]!=WEIGHTS["score.pt"] or cfg["f0"]!=WEIGHTS["f0.pt"]
                or sel["signature"]!=digest(cfg)):raise ValueError("baseline lock")
            with (p/"test.csv").open(encoding="utf-8-sig") as f:
                baseline=[r for r in csv.DictReader(f) if r["method"]=="flow" and r["mode"]=="grid"]
        paths[filename]=p/sel["file"]
    hot=root/(PREFIX+"hot-2028900")
    archives["hot"]=archive(hot)
    if read_json(hot/"run.json")["exact"]!=500:raise ValueError("graph regression")
    if [int(r["case"]) for r in baseline]!=list(range(500)):raise ValueError("baseline rows")
    return c,paths,archives,baseline


@torch.no_grad()
def offline(modules,name,x):
    # Reconstruct the old grid rollout from scratch for state-level checks only.
    flow,net,head,reader,lag=modules
    d=x.device
    rng=generator(d,name,"online")
    torch.randn(1,2,56,112,device=d,generator=rng)
    cold=generator(d,name,"blind-start")
    grid=depth_grid(d)
    observer=Observer(lag)
    w,prev,h=[],None,None
    outputs=[]
    for i in range(len(x)):
        m=head.plan(net,z)[0] if i else periodic("fixed",1,d)
        y=reveal(x[i:i+1],m)
        if i:z=head.assimilate(net,z,y,m,process_noise(net,packed(net,z),rng),None)
        else:z=flow.draw(y,m,cold,"flow")
        one,w,prev=input_step(w,prev,z,y,m,grid)
        img,h=sequence(reader,one,h)
        observer(one,img,h)
        outputs.append((m,img[:,0],z,h,prev))
    return (*[torch.cat(v) for v in zip(*outputs)],torch.as_tensor(observer.output(),device=d))


@torch.no_grad()
def stream(api,name,x,delay,audit=False,host=False):
    d=api.device
    images,indices,corrections,states=[],[],[],[]
    dt=[]
    begin=tick(d)
    api.reset(name,delay)
    for j in range(len(x)):
        t0=begin if j==0 else tick(d)
        ix=api.plan()
        t1=tick(d)
        # Only the external instrument can see data outside the decided scan.
        values=x[j].index_select(1,ix.to(x.device)).T.contiguous()
        cur,late=api.receive(ix,values)
        if host:
            cur=cur.cpu()
            if late is not None:late=late.cpu()
        end=tick(d)
        if audit:states.append((api.hot.z.clone(),api.hot.state.clone(),api.hot.prev.clone()))
        indices.append(ix)
        images.append(cur)
        if late is not None:corrections.append(late)
        dt.append((t1-t0,end-t1,end-t0))
    elapsed=tick(d)-begin
    m=torch.zeros(len(x),112,dtype=torch.bool).scatter_(1,torch.stack(indices),True)
    y=torch.stack(images)
    u=torch.stack([images[0],*corrections,images[-1]]) if delay else y
    if u.shape!=y.shape or not torch.all(m.sum(1)==14):raise ValueError("stream")
    return (m.to(d),y.to(d),u.to(d)),[torch.cat(q) for q in zip(*states)],np.asarray(dt)*1e3,elapsed


def audit(reference,values,states):
    m,y,z,h,mu,u=reference
    a,b,c=values
    if not torch.equal(m,a):raise ValueError("action")
    err={}
    pairs=[("image",y,b),("late",u,c)]
    if states:pairs+=list(zip(("z","h","mu"),(z,h,mu),states,strict=True))
    for key,old,new in pairs:
        delta=float((old-new).abs().max())
        if not np.isfinite(delta) or delta>1e-6:raise ValueError((key,delta))
        err[key+"_max"]=delta
    return err


def timing(dt,wall):
    out=dict(first_ms=dt[0,2],first_warm_ms=dt[1,2],wall_s=wall,
             warm_s=dt[1:,2].sum()/1000,fps=len(dt)/wall)
    for j,label in enumerate(("decision","sample_read","serial")):
        v=dt[2:,j]
        out.update({label+"_ms":v.mean(),label+"_p50":np.median(v),label+"_p95":np.quantile(v,.95)})
    return out


def score(x,y,m):
    row=evaluate(x,y,m,y[0])
    if len(x)<16:
        for k,v in list(row.items()):
            if k.startswith("all_"):row["tail_"+k[4:]]=v
    from .rb_metrics import measure_frames
    first=measure_frames(np.concatenate([x[:1],x[:9]]),np.concatenate([y[:1],y[:9]]),
                         np.concatenate([m[:1],m[:9]]))
    for metric in ("psnr","ssim","mae","unobserved_mae"):
        row["first_"+metric]=first[0][metric]
        row["warm8_"+metric]=np.mean([r[metric] for r in first[1:]])
        row["first8_"+metric]=np.mean([r[metric] for r in first[:8]])
    return row


def verify_prior(old,q,m):
    if old["mask"]!=raw(m[0]) or int(old["frames"])!=len(m):raise ValueError("flow-grid source")
    for k in ("all_psnr","all_ssim","first_psnr","warm8_psnr","all_unobserved_mae","warm_psnr","tail_psnr"):
        if abs(float(old[k])-q[k])>1e-5:raise ValueError("baseline mismatch "+k)


def run_case(api,modules,name,x,i,old):
    resident=torch.as_tensor(x,device=api.device)
    ref=offline(modules,name,resident)
    value,states,_,_=stream(api,name,resident,True,audit=True)
    audit_row=audit(ref,value,states)
    del states,value
    mask=ref[0].cpu().numpy()
    truth=x
    rows=[]
    timings={}
    for index in (i%2,1-i%2,2):
        host=index==2
        delayed=index==1
        values,_,dt,wall=stream(api,name,torch.as_tensor(x) if host else resident,delayed,host=host)
        if not torch.equal(values[0],ref[0]) or not torch.equal(values[1],ref[1]):
            raise ValueError("mask or immediate output changed")
        if delayed:audit(ref,values,[])
        mode=("immediate","lag1","host")[index]
        y=values[2].cpu().numpy()
        if not host:
            q=score(truth,y,mask)
            if not delayed:verify_prior(old,q,mask)
            rows.append(dict(case=i,mode=mode,mask=raw(mask),**audit_row,**q,**timing(dt,wall)))
        timings[mode]=dict(dt=dt.tolist(),wall_s=wall)
    return rows,timings


def pooled(records):
    result=[]
    for mode in ("immediate","lag1","host"):
        a=[np.asarray(r[mode]["dt"]) for r in records]
        wall=np.array([r[mode]["wall_s"] for r in records])
        steady=np.concatenate([v[2:] for v in a])
        if len(steady)!=87167:raise ValueError("steady")
        for key,v in (("cold_ms",np.array([t[0,2] for t in a])),
                      ("decision_ms",steady[:,0]),("sample_read_ms",steady[:,1]),
                      ("serial_ms",steady[:,2]),("wall_s",wall)):
            result.append(dict(mode=mode,metric=key,n=len(v),mean=v.mean(),
                p50=np.median(v),p95=np.quantile(v,.95),wall_fps=88167/wall.sum()))
    return result


def main(out,data):
    start=perf_counter()
    device=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("card")
    atomic_json(out/"device.json",environment(device))
    c,paths,archives,old=assets(out)
    names=c["groups"]["test"]
    if len(set(names))!=500 or len(names)!=500:raise ValueError("test")
    lock=dict(revision=(out/"revision.txt").read_text().strip(),test=digest(names),files=TEACHER,
        weights=WEIGHTS,source=archives,readout="BFmem 811, optional 2027094",precision="FP32",
        init="ColdFlow 4, grid phase 0",budget=14,particles=4,nfe=2,
        timing="synchronized, mask D2H 112 bool, sorted 14 int64 indices; sample, update, projection; exclude physical wait",
        host="additional host-only input path: 6272 bytes H2D and 50176 bytes D2H per frame excluding indices",
        resident="frame and display GPU resident; 14 indices H2D for gather and again for scatter",
        tolerances="exact mask and immediate, 1e-6 states and late, 1e-5 case metrics")
    bind(out,lock)
    t=tick(device)
    modules=weights(paths,device)
    load_s=tick(device)-t
    api=SparseOnline(modules,device,True)
    t=tick(device)
    stream(api,"startup",torch.zeros(5,112,112,device=device),True)
    setup_s=tick(device)-t
    atomic_json(out/"startup.json",dict(load_s=load_s,capture_s=api.hot.capture_s,warmup_s=setup_s))
    rows,records=[],[]
    for i,n in enumerate(names):
        path=out/"cases"/f"{i:03}.json"
        sig=digest([lock,i,c["files"][n],old[i]])
        if not path.exists():
            if fingerprint(data/"test"/n)!=c["files"][n]["file"]:raise ValueError("input")
            x=frames_for(data,"test",n)[...,0]
            if len(x)!=c["files"][n]["count"]:raise ValueError("truncated")
            pair,times=run_case(api,modules,n,x,i,old[i])
            atomic_json(path,dict(signature=sig,pair=pair,times=times))
        result=read_json(path)
        if result["signature"]!=sig:raise ValueError("resume")
        rows.extend(result["pair"])
        records.append(result["times"])
        if i<3 or (i+1)%10==0:print("ONLINE",i+1,round(perf_counter()-start,1),flush=True)
    for mode in ("immediate","lag1"):
        arm=[r for r in rows if r["mode"]==mode]
        if [r["case"] for r in arm]!=list(range(500)) or sum(r["frames"] for r in arm)!=88167:
            raise ValueError("coverage")
    table(out/"cases.csv",rows)
    table(out/"summary.csv",pooled(records))
    atomic_json(out/"run.json",dict(source=archives,wall_s=perf_counter()-start,
        peak_bytes=torch.cuda.max_memory_allocated(),matches=500,
        exact=sum(max(r[k+"_max"] for k in ("image","late","h","z","mu"))==0 for r in rows[::2])))
    report_bundle(out,["model_run.json","device.json","startup.json","cases.csv","summary.csv","run.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("ONLINE_OK",500,88167,flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
