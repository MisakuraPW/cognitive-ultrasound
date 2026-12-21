"""Train and evaluate Dual on its own sparse stream, including the first frame."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch
from .rb_dual_run import (fit, Dual, BATCH, BLOCK, LIMIT, configure, environment, bind,
    read_json, atomic_json, table, digest, load, sha256, finish, stats, raw, PREFIX)
from .rb_online import WEIGHTS, ColdFlow, StudentFlow, Strategy
from .rb_testbank import fingerprint
from .predict_core import packed, process_noise, reveal, generator, tick
from .hybrid_contract import truth, lock_cohort, ROOT
from .cross_lock import ORDER
from .rb_cover import Sweep
from .rb_age import AgeHead

SCORE_ARMS=("scoref","localf")
TRACE=dict(localf="local",spreadf="spread",scoref="score",lastw="last",lastf="last")
RISK="3f7b06fa613f6e2eddb935b7e4824f47a9890503c26ceccc21be1d5fa3441d2f"
LOCAL_COEF=.5


def cohort():
    c=lock_cohort(ROOT/"configs/student_1024.yaml",ROOT/"configs/splits/split.yaml")
    a=c["cases"]
    v=a["development"]
    groups=dict(train=a["train"],dev=v[104:204],val=v[204:]+v[:104],test=a["test"])
    if (digest(v[-64:])!=ORDER or [len(x) for x in groups.values()]!=[1024,100,400,500]
        or len(set().union(*groups.values()))!=2024):
        raise ValueError("cohort mismatch")
    return c["identity"],groups


def frozen(root,arm,d):
    if arm in ("jumpw","lastw"):return None,{}
    if arm not in ("jumpf","scoref","lastf","localf","spreadf"):raise ValueError(arm)
    p=root/(PREFIX+"cold-flow-2027840")
    s=read_json(p/"selected.json")
    if s["sha"]!=WEIGHTS["flow.pt"]:raise ValueError("cold selection")
    paths={"flow.pt":p/s["file"],"f0.pt":root/"flow-student-1024-a-large-1937651-1937654"/"selected.pt"}
    if arm in SCORE_ARMS:paths["score.pt"]=root/"flow-student-belief-hset-score-1977239"/"selected.pt"
    hashes={k:sha256(v) for k,v in paths.items()}
    models=ColdFlow(),StudentFlow("a-large",stable=True),Strategy("score" if arm in SCORE_ARMS else "original")
    for key,model in zip(("flow.pt","f0.pt","score.pt"),models):
        if key in paths:
            if hashes[key]!=WEIGHTS[key]:raise ValueError(key)
            weights=load(paths[key])
            model.load_state_dict(weights["model"] if key=="f0.pt" else weights)
        model.eval().requires_grad_(False).to(d)
    if arm=="spreadf":
        p=root/(PREFIX+"risk-2032314")/"predictors.json"
        if sha256(p)!=RISK:raise ValueError("wrong next-risk model")
        hashes["risk"]=RISK
        models=(*models,read_json(p)["next"])
    return models,hashes


def action(t,arm,d,models,z):
    if arm in SCORE_ARMS and t:
        _,net,head=models
        return head.plan(net,z)[0]
    return (torch.arange(112,device=d)%8==3*t%8)[None]


def check(m,arm):
    if m.dtype!=bool or m.shape[1:]!=(112,) or not (m.sum(1)==14).all():raise ValueError("line count")
    n=1 if arm in SCORE_ARMS else len(m)
    if arm.startswith("last") or arm=="spreadf":
        n=min(8,len(m))
        k=(len(m)-n)//16
        if not m[n:n+16*k].reshape(k,16,112).any(1).all():raise ValueError("missed aligned block")
    np.testing.assert_array_equal(m[:n],np.arange(112)%8==(3*np.arange(n)[:,None])%8)


@torch.no_grad()
def stream(x,name,arm,models,reader=None,delayed=True,audit=None):
    """Only the simulator sees x. Training uses the identical acquisition loop, without a reader."""
    d=x.device
    if (models is None)!=(arm in ("jumpw","lastw")):raise ValueError("model use")
    if models is not None:
        flow,net,head=models[:3]
        if arm=="localf":
            head=AgeHead(head,"local",LOCAL_COEF)
            models=(flow,net,head)
        cold=generator(d,name,"blind-start")
        rng=generator(d,name,"online")
        torch.randn(1,2,56,112,device=d,generator=rng)  # exact warm stream offset
    sweep=Sweep("last",None,d) if arm.startswith("last") else None
    if arm=="spreadf":sweep=Sweep("spread",models[3],d)
    z=s=None
    measurements,masks,states=[],[],[]
    now,late,priors,clock=[],[],[],[]
    start=tick(d)
    for t in range(len(x)):
        t0=tick(d)
        m=sweep.action(t) if sweep is not None else action(t,arm,d,models,z)
        masks.append(m.cpu())
        ready=tick(d)
        y=reveal(x[t:t+1],m)
        if models is not None:
            if t:z=head.assimilate(net,z,y,m,process_noise(net,packed(net,z),rng),None)
            else:z=flow.draw(y,m,cold,"flow")
        if sweep is not None:sweep.observe(y,m,z if arm=="spreadf" else None)
        if reader is None:
            measurements.append(y)
            if z is not None:states.append(z)
            continue
        got=tick(d)
        cur,_,prior,extra=reader(y,m,z,s,delayed=False)
        instant=tick(d)
        if delayed and t>=2:late.append(reader.refine(s,cur,*extra))
        end=tick(d)
        clock.append([ready-t0,got-ready,instant-got,end-instant,instant-t0,end-t0])
        if audit is not None:audit(z,cur)
        now.append(cur.image)
        priors.append(prior)
        s=cur
    wall=tick(d)-start
    m=torch.cat(masks)
    check(m.numpy(),arm)
    if reader is None:
        z=torch.cat(states).cpu() if states else torch.zeros(1).expand(len(x),4,56,112)
        if states and not torch.isfinite(z).all():raise ValueError("nonfinite particle")
        return dict(label=x.cpu(),mask=m,y=torch.cat(measurements).cpu(),z=z)
    now=torch.cat(now)
    back=torch.cat([now[:1],*late,now[-1:]]) if delayed else now
    return (m.numpy(),now.cpu().numpy(),back.cpu().numpy(),torch.cat(priors).cpu().numpy(),
            np.asarray(clock)*1000,wall)


def metrics(x,result):
    m,y,u,p,c,wall=result
    # Use the actual reader at t=0. No common CASL image or posterior.
    row=stats(dict(label=x,mask=m),dict(prediction=y[0,...,None]),y,u,p,np.column_stack([c[:,2],c[:,3],c[:,2]+c[:,3]]))
    # stats' dual timing is reserved for the two reader heads only.
    for j,k in enumerate(("plan","observe","reader","extra","instant","both")):
        v=c[2:,j]
        row[k+"_ms"]=v.mean()
        row[k+"_p50"],row[k+"_p95"]=np.percentile(v,[50,95])
        row[k+"_warm_s"]=c[1:,j].sum()/1000
        row[k+"_cold_ms"]=c[0,j]
    row.update(serial_wall_s=wall,first_total_ms=c[0,4],first_warm_total_ms=c[1,4])
    for prefix,img in [("",y),("late_",u)]:
        mse=np.square(img-x,dtype=np.float64).mean((1,2))
        psnr=10*np.log10(4/np.maximum(mse,1e-12))
        row[prefix+"first8_psnr"]=psnr[:8].mean()
        row[prefix+"worst8_psnr"]=np.convolve(psnr,np.ones(8)/8,"valid").min()
    row["never"]=int((~m.any(0)).sum())
    row["blind3"]=np.mean(~np.logical_or.reduce(
        [np.pad(m,( (0,0),(1,1) ))[i:i+len(m)-2,j:j+112] for i in range(3) for j in range(3)]))
    return row


def video(data,part,name,d):
    role="development" if part in ("dev","val") else part
    x=truth(data,role,name,64 if part in ("train","dev") else 2**31-1)
    return torch.as_tensor(x[...,0],device=d)


def prior_trace(root,part,i,m,rule):
    # Optional post-hoc identity check only. Archived masks never feed the stream.
    job="age-2032949" if rule=="local" else "cover-2032735"
    file=root/(PREFIX+job)/part/f"{i:03}.json"
    if not file.exists():return 0
    receipt=read_json(file)
    if receipt["bits"][rule]!=np.packbits(m,axis=1).tobytes().hex():
        raise ValueError(rule+" vs "+job)
    return 1


def main(out,data,arm):
    start=perf_counter()
    d=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("card")
    atomic_json(out/"device.json",environment(d))
    identity,groups=cohort()
    torch.manual_seed(811)
    net=Dual("w" if arm in ("jumpw","lastw") else "predict").to(d)
    models,weights=frozen(out.parent,arm,d)
    print("MATCHED_START",arm,identity,flush=True)
    sources={part:[fingerprint(data/("val" if part=="dev" else part)/n) for n in names]
             for part,names in groups.items()}
    lock=dict(revision=(out/"revision.txt").read_text().strip(),seed=811,arm=arm,
        parameters=sum(p.numel() for p in net.parameters()),prefix=64,truncate=BLOCK,aux=.1,
        batch=BATCH,patience=8,delta=.005,epochs=LIMIT,dev="equal current/lag1 t=1..N-2 PSNR dev100",
        cohort=identity,groups=digest(groups),inputs=digest(sources),weights=weights,
        cold="phase0, no prior files",nfe=[4,2] if models else [0,0],precision="FP32",
        local_coef=LOCAL_COEF if arm=="localf" else None,
        rng="blind-start, online offset 2x56x112" if models else "none")
    bind(out,lock)
    if not (out/"selected.json").exists():
        cache={}
        logs=[]
        for part in ("train","dev"):
            cache[part]=[]
            for i,n in enumerate(groups[part]):
                x=video(data,part,n,d)
                a=stream(x,n,arm,models)
                cache[part].append(a)
                logs.append(dict(split=part,case=i,frames=len(x),mask=raw(a["mask"].numpy()),
                                 y=raw(a["y"].numpy()),z=raw(a["z"].numpy()) if models else "none"))
                if i<2 or (i+1)%64==0:print("MATCHED_BANK",part,i+1,round(perf_counter()-start,1),flush=True)
        path=out/"training_index.json"
        idx=dict(digest=digest(logs),frames=sum(r["frames"] for r in logs))
        if path.exists() and read_json(path)!=idx:raise ValueError("prefix change")
        atomic_json(path,idx)
        table(out/"prefix.csv",logs)
        fit(out,lock,d,net,cache["train"],cache["dev"])
        del cache
    sel=read_json(out/"selected.json")
    if sel["signature"]!=digest(lock) or sel["sha"]!=sha256(out/sel["file"]):raise ValueError("selection")
    net.load_state_dict(load(out/sel["file"]))
    net.eval()
    summary=[]
    for part,total in (("val",67996),("test",88167)):
        rows=[]
        checked=0
        for i,n in enumerate(groups[part]):
            dest=out/part/f"{i:03}.json"
            sig=digest([sel,part,i,n,sources[part][i]])
            if not dest.exists():
                x=video(data,part,n,d)
                res=stream(x,n,arm,models,net)
                if i<2:
                    off=stream(x,n,arm,models,net,False)
                    for j in (0,1,3):np.testing.assert_array_equal(res[j],off[j])
                row=dict(case=i,**metrics(x.cpu().numpy(),res))
                atomic_json(dest,dict(sig=sig,row=row,bits=np.packbits(res[0],axis=1).tobytes().hex()))
            rec=read_json(dest)
            row=rec["row"]
            m=np.unpackbits(np.frombuffer(bytes.fromhex(rec["bits"]),np.uint8)).reshape(row["frames"],112).astype(bool)
            if rec["sig"]!=sig or row["case"]!=i or row["mask"]!=raw(m):raise ValueError("resume")
            check(m,arm)
            if arm in TRACE:checked+=prior_trace(out.parent,part,i,m,TRACE[arm])
            rows.append(row)
            if i<2 or (i+1)%25==0:print("MATCHED",part,i+1,round(perf_counter()-start,1),flush=True)
        if sum(r["frames"] for r in rows)!=total:raise ValueError("frame coverage")
        if part=="val":table(out/"val.csv",rows)
        summary.append(dict(split=part,arm=arm,frames=total,n=len(rows),epoch=sel["epoch"],
            matched_2032735=0 if arm=="localf" else checked,matched_2032949=checked if arm=="localf" else 0,masks=digest([r["mask"] for r in rows]),
            **{k:np.mean([r[k] for r in rows]) for k in ("all_psnr","all_ssim","all_unobserved_mae",
                "all_temporal_mae","tail_psnr","first8_psnr","worst8_psnr","cold_psnr","late_all_psnr",
                "lag1_psnr","late_lag1_psnr","plan_ms","observe_ms","reader_ms","extra_ms","instant_ms",
                "both_ms","serial_wall_s","first_total_ms","never","blind3")}))
    table(out/"summary.csv",summary)
    atomic_json(out/"run.json",dict(wall_s=perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(),
        timing="Single video, resident samples, mask D2H, synchronized stages, no scan or display. "
               "instant through current image, both includes optional t-1 refinement, steady t>=2."))
    finish(out,rows,["curve.csv","dev100.csv","selected.json","val.csv","summary.csv","prefix.csv","training_index.json"])


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
