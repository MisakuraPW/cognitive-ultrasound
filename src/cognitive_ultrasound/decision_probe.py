"""Stage I. Decision sufficiency under controlled and autonomous histories."""
import csv
import sys
import time
from pathlib import Path
import numpy as np
from .local_probe import MANIFEST,CASES,PARENT,reference
from .selector_pair import inputs,metric,one_branch
from .fusion_eval import (artifact,fetch,commit_array,read,sha256,digest,read_json,
    atomic_json,bind,table,report_bundle,SHA)
from .predict_report import interval

N=32
TIMES=(3,10,24,48)
WIDTHS={"base":448,"m28":364,"d84":364,"d56":280}
ARMS=("base",)+tuple(path+"_"+k for path in ("read","write") for k in list(WIDTHS)[1:])
IMPULSE=["lag","zone","columns","prior_sd"]+[k+"_"+v for k in ("mu","sd","offdiag")
    for v in ("real","null","rms","seed_cos")]


def context(out,data):
    _,base,_,_,shared,info,old,_=inputs(out,data,"f0")
    parent=out.parent/PARENT
    if sha256(parent/"model_run.json")!=MANIFEST or sha256(parent/"cases.csv")!=CASES:
        raise ValueError("reference identity")
    r=read_json(parent/"model_run.json")
    if (r["reference"]!=digest(info) or r["score"]!=SHA or
        r["evaluation"]!=digest(info["names"][:64]) or sha256(base/"selected.pt")!=r["models"]["f0"]):
        raise ValueError("source mismatch")
    lock=dict(revision=(out/"revision.txt").read_text().strip(),parent=MANIFEST,
        baseline=CASES,cohort=digest(info["names"][:N]),n=N,times=list(TIMES),widths=WIDTHS,
        selector=SHA,arms=list(ARMS),backend=r["backend"],particles=4,nfe=2,lines=14,
        branch="impulse/0,1; recorded continuation",main="online",solver="single16")
    bind(out,lock)
    return base,shared,info,old,parent,digest(lock)


def actions(out,data):
    import torch
    from .local_correct import Strategy,load
    from .decision_chart import evaluate
    from .predict_run import configure,environment,StudentFlow
    from .belief_equation import matrices
    base,shared,info,old,parent,lock=context(out,data)
    device=configure(False,3)
    net=StudentFlow("a-large",stable=True)
    net.load_state_dict(load(base/"selected.pt")["model"],strict=True)
    head=Strategy("score")
    head.load_state_dict(load(old/"selected.pt"),strict=True)
    net.to(device).eval().requires_grad_(False)
    head.to(device).eval().requires_grad_(False)
    p=torch.as_tensor(matrices(np.asarray(info["kernel"]))[0]["joint"],device=device,dtype=torch.float64)
    atomic_json(out/"torch.json",environment(device))
    start=time.monotonic()
    for i,n in enumerate(info["names"][:N]):
        x,a,src=read(shared,data,n,info)
        file=artifact(out,"fm",n)
        key=digest([src,lock])
        if fetch(file,key) is not None:continue
        ref=reference(parent,shared,n,src)
        xx=torch.as_tensor(x[...,0],device=device)
        init=[torch.as_tensor(q[None],device=device) for q in
              (a["resume_posterior_samples"][...,-1],a["mask"],a["measurement"][...,0])]
        result=evaluate(net,head,xx,init,n,p,ARMS,TIMES,torch.as_tensor(ref["masks"],device=device))
        if not all(np.isfinite(z).all() for z in result.values()):raise FloatingPointError("state")
        commit_array(file,result,source=key)
        print("DECISION_ACTION",i+1,round(time.monotonic()-start,2),flush=True)


def score(engine,x,a,fm,ref,i,baseline):
    def replay(m):
        if m.dtype!=bool or not (m.sum(1)==14).all():raise ValueError("mask")
        r=engine.run(a,m,np.where(m[:,None,:,None],x,np.float32(0)))
        np.testing.assert_array_equal(r["keys"],ref["keys"])
        return dict(**r,masks=m)
    # Earlier summaries have no 16-step latent windows. Recover them once
    # to pair the one-step branches; cross-check against the archived PSNR.
    b=replay(ref["masks"])
    rows=[]
    for tag in ARMS:
        m=fm["mask_"+tag]
        r=b if np.array_equal(m,b["masks"]) else replay(m)
        q=[metric(u,v,t) for u,v,t in zip(x[1:],r["images"][1:],m[1:],strict=True)]
        free=~(m[1:]|b["masks"][1:])
        def shared_mae(pred):
            return (abs(pred[1:]-x[1:])[...,0].mean(1)*free).sum(1)/free.sum(1)
        row=dict(case=i,arm=tag,warm=len(q),dof=WIDTHS[tag.split("_")[-1]]*56,
                 psnr_late=np.mean([v["psnr"] for v in q[-16:]]),
                 common_mae_diff=(shared_mae(r["images"])-shared_mae(b["images"])).mean(),
                 overlap=(m[1:]&b["masks"][1:]).sum(1).mean())
        row.update({k:np.mean([v[k] for v in q]) for k in q[0]})
        if tag=="base":
            if int(baseline["warm"])!=len(q):raise ValueError("length")
            print("BASE_CHECK",i,row["psnr"]-float(baseline["psnr"]),flush=True)
        row.update(zip(("mu_error","sd_error","gram_cos","score_cos","plan_overlap","gain","own_mu_error"),
                       fm["geometry_"+tag].tolist(),strict=True))
        for key in ("fixed","memory","own","both","bothbase"):
            for j,name in enumerate(("mae","crps","sd")):
                v=fm[key+"_"+tag][:,j]
                row[key+"_"+name]=v.mean()
                row[key+"_late_"+name]=v[-16:].mean()
        if not all(np.isfinite(v) for k,v in row.items() if k!="arm"):raise FloatingPointError(tag)
        rows.append(row)
    trials=[]
    for j,t in enumerate(t for t in TIMES if t<len(x)):
        plans={k:fm["plan_"+k][j] for k in ARMS}
        np.testing.assert_array_equal(plans["base"],b["masks"][t])
        free=~np.stack(list(plans.values())).any(0)
        cache={}
        for tag,m in plans.items():
            if m.sum()!=14:raise ValueError("branch budget")
            if m.tobytes() not in cache:
                cache[m.tobytes()]=one_branch(engine,b,x,t,m)
            y=cache[m.tobytes()]
            if tag=="base":np.testing.assert_allclose(y,b["images"][t],rtol=2e-4,atol=2e-4)
            trials.append(dict(case=i,t=t,arm=tag,common_mae=abs(y-x[t])[:,free].mean(),
                               overlap=(m&plans["base"]).sum(),**metric(x[t],y,m)))
    return dict(rows=rows,branches=trials,impulse=[dict(case=i,**dict(zip(IMPULSE,row,strict=True)))
           for row in fm["impulse"].tolist()])


def back(out,data,checkpoint):
    from .recon_single import SingleReplay
    _,shared,info,_,parent,lock=context(out,data)
    if {f.relative_to(checkpoint).as_posix():sha256(f) for f in checkpoint.rglob("*") if f.is_file()}!=info["official"]:
        raise ValueError("official weights")
    with (parent/"cases.csv").open(encoding="utf-8-sig") as f:
        baseline={int(r["case"]):r for r in csv.DictReader(f) if r["arm"]=="transfer"}
    engine=SingleReplay(checkpoint,16)
    tables={"rows":[],"branches":[],"impulse":[]}
    start=time.monotonic()
    for i,n in enumerate(info["names"][:N]):
        x,a,src=read(shared,data,n,info)
        ref=reference(parent,shared,n,src)
        file=artifact(out,"fm",n)
        fm=fetch(file,digest([src,lock]))
        np.testing.assert_array_equal(fm["mask_base"],ref["masks"])
        output=artifact(out,"scored",n).with_suffix(".json")
        key=digest([lock,src,sha256(file)])
        if not output.exists():
            atomic_json(output,dict(key=key,**score(engine,x,a,fm,ref,i,baseline[i])))
        saved=read_json(output)
        if saved["key"]!=key:raise ValueError("resume")
        for k in tables:tables[k].extend(saved[k])
        print("DECISION_BACK",i+1,round(time.monotonic()-start,2),flush=True)
    for k,rows in tables.items():
        if len(set(r["case"] for r in rows))!=N:raise ValueError(k)
        table(out/(k+".csv"),rows)
    cases=tables["rows"]
    if len(cases)!=N*len(ARMS):raise ValueError("count")
    summary={tag:{k:interval([r[k]-b[k] for r,b in zip(cases[j::len(ARMS)],cases[::len(ARMS)],strict=True)])
        for k in ("fixed_crps","own_crps","plan_overlap","psnr","psnr_late","ssim","gain")}
        for j,tag in enumerate(ARMS) if j}
    atomic_json(out/"summary.json",dict(deltas=summary,reference_delta=[
        r["psnr"]-float(baseline[r["case"]]["psnr"]) for r in cases if r["arm"]=="base"]))
    report_bundle(out,["model_run.json","summary.json","revision.txt","torch.json"]+[k+".csv" for k in tables])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("DECISION_OK",len(cases),len(tables["branches"]),len(tables["impulse"]),flush=True)


if __name__=="__main__":
    out,data,checkpoint=map(Path,sys.argv[1:4])
    if sys.argv[4]=="fm":actions(out,data)
    elif sys.argv[4]=="back":back(out,data,checkpoint)
    else:raise ValueError("phase")
