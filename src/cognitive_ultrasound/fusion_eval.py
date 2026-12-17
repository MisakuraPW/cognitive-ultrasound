"""Locked held-val replay. Torch and JAX run in distinct processes."""
import sys
import time
from pathlib import Path
import numpy as np
from .hset_report import chosen, table, report_bundle, read_json, atomic_json, sha256, digest
from .cross_lock import plan, read, fetch, commit_array, artifact, locked, bind, WEIGHT, TEACHER, fingerprint
from .hybrid_contract import truth, official_seed, case_file
from .belief_equation import matrices, gain
from .speedbench import measurements

SCORE = "flow-student-belief-hset-score-1977239"
SHA = "a5b1014b1acc99bab83fab33fb1614713837d04dc773ab632b8d2187b86a42d3"
REF = ("f0","score","template","empirical")


def population(full):
    if len(set(full)) != 500 or len(full)!=500:
        raise ValueError("validation identity")
    return full[104:168],full[204:364]


def long_population(full):
    population(full)
    return full[364:428]


def setup(out,data,*,long=False):
    root,base,c,v=locked(out,data)
    ident,full,_=plan()
    dev,names=population(full)
    if long:
        names=long_population(full)
    old=out.parent/SCORE
    h=read_json(old/"model_run.json")
    if (chosen(old)["weights"]!=SHA or h["f0"]!=WEIGHT or h["arm"]!="score" or
        ident!=c["cohort"] or v["cases"]!=full[104:204] or
        set(names+dev)&set(c["groups"]["train"]+c["groups"]["test"])):
        raise ValueError("cohort or old checkpoint")
    info=dict(names=names,order=digest(names),development=digest(dev),cap=64,
              teacher=TEACHER,f0=WEIGHT,score=SHA,seed=c["seed"],official=c["official"],
              files={n:fingerprint(data/"val"/n) for n in names},kernel=h["kernel"],
              arms=list(REF),revision=(out/"revision.txt").read_text().strip(),
              precision="fp32",particles=4,nfe=2,lines=14,backend=[500,50])
    if long:
        info.update(cap=None,arms=["f0","score"],backend=[500,50,16],window=450,full_video=True)
    bind(out,info)
    return base,info


def official(checkpoint,info):
    from .hybrid_casl import Official
    if {f.relative_to(checkpoint).as_posix():sha256(f) for f in checkpoint.rglob("*") if f.is_file()}!=info["official"]:
        raise ValueError("CASL checkpoint")
    return Official(checkpoint)


def cold_starts(out,data,checkpoint,*,long=False):
    from .student_casl import cold_archive
    _,info=setup(out,data,long=long)
    _,_,c,_=locked(out,data)
    old=out.parent/("casl-flow-handoff-"+str(c["cold_job"]))
    if sha256(old/"manifest.json")!=c["cold_source_manifest"]:
        raise ValueError("old source")
    engine=None
    for i,n in enumerate(info["names"]):
        path=artifact(out,"cold",n)
        key=digest([info,n])
        if fetch(path,key) is not None:
            continue
        x=truth(data,"development",n,2)
        src="live"
        if case_file(old/"cold","development",n).is_file():
            a,src=cold_archive(old,"development",n,x,info["seed"])
        else:
            if engine is None:
                engine=official(checkpoint,info)
            a=engine.cold(x[0],official_seed(info["seed"],n))
        commit_array(path,a,source=key,origin=src)
        print("FUSION_COLD",i+1,src,float(a["seconds"]),flush=True)


def policies(out,base,info):
    import torch
    from .hset_train import configure,StudentFlow,load,Strategy,environment
    from .hset_fixed import Fixed
    device=configure(False,3)
    model=StudentFlow("a-large",stable=True)
    model.load_state_dict(load(base/"selected.pt")["model"])
    model.to(device).eval().requires_grad_(False)
    score=Strategy("score")
    score.load_state_dict(load(out.parent/SCORE/"selected.pt"))
    p=torch.as_tensor(matrices(np.asarray(info["kernel"]))[0]["joint"],device=device,dtype=torch.float64)
    heads=dict(f0=Strategy("original"),score=score.to(device).eval(),template=Fixed(p,0.),empirical=Fixed(p,1.))
    atomic_json(out/"torch.json",environment(device))
    return model,p,heads


def actions(out,data,shared,info,model,p,heads,record,limit,*,full=False):
    import torch
    from .hset_train import rollout
    from .cross_fm import measure
    from .predict_core import depth_chart
    for i,n in enumerate(info["names"][:limit]):
        if fingerprint(data/"val"/n)!=info["files"][n]:
            raise ValueError("input changed")
        x,a,src=read(shared,data,n,info,full=full)
        x=torch.as_tensor(x[...,0],device=p.device)
        init=[torch.as_tensor(q[None],device=p.device) for q in
              (a["resume_posterior_samples"][...,-1],a["mask"],a["measurement"][...,0])]
        for arm,head in heads.items():
            path=artifact(out,"actions_"+arm,n)
            key=digest([src,record,arm])
            if fetch(path,key) is not None:
                continue
            elapsed=[]
            z,m,row=rollout(model,head,x,init,n,p,timings=elapsed)
            v=measure(z,depth_chart(x[1:]),~m[1:])
            row.update(fm_mae=float(v[:,0].mean()),crps=float(v[:,1].mean()),
                       peak=torch.cuda.max_memory_allocated())
            commit_array(path,dict(mask=m.cpu().numpy(),ms=np.array(elapsed)),source=key,stats=row)
        print("FUSION_MASK",i+1,flush=True)


def proxy(x,masks,p):
    idx=np.flatnonzero(masks[0])
    u=np.stack([np.interp(np.arange(112),idx,r[idx]) for r in x[0,...,0]])
    values=[]
    for y,h in zip(x[1:,...,0],masks[1:]):
        j=np.flatnonzero(h)
        u+=(y[:,j]-u[:,j])@gain(p,j,True)
        e=y-u
        values.append([np.mean(e**2),np.mean(e.reshape(56,2,112).mean(1)**2)])
    return np.array(values)


def quality(x,r):
    return np.array([[q[k] for k in ("psnr","ssim","mae","unobserved_mae")]
        for y,img,m in zip(x[1:],r["images"][1:],r["masks"][1:])
        for q in [measurements(y,img,np.broadcast_to(m[None,:,None],y.shape))]])


def evaluate(out,data,checkpoint,shared,info,arms,record,limit,extras=()):
    from .cross_casl import replay
    engine=official(checkpoint,info)
    p=matrices(np.asarray(info["kernel"]))[0]["joint"]
    rows=[]
    frames=[]
    gpu=engine.jax.devices()[0].device_kind
    for i,n in enumerate(info["names"][:limit]):
        x,a,src=read(shared,data,n,info)
        keys=None
        for arm in arms:
            path=artifact(out,"actions_"+arm,n)
            b=fetch(path,digest([src,record,arm]))
            mask=b["mask"]
            key=digest([src,record,arm,sha256(path)])
            dest=artifact(out,"replay_"+arm,n)
            r=fetch(dest,key)
            if r is None:
                start=time.perf_counter()
                r=replay(engine,x,a,mask)
                commit_array(dest,r,source=key,seconds=time.perf_counter()-start)
            if out!=shared:
                keys=reference_result(shared,n,src,"f0")["keys"]
            if (not np.array_equal(mask,r["masks"]) or not (mask.sum(1)==14).all()
                or not np.array_equal(r["images"][0],a["prediction"])
                or (keys is not None and not np.array_equal(keys,r["keys"]))):
                raise ValueError("cold, trajectory, budget or noise")
            keys=r["keys"]
            q=quality(x,r)
            analytic=proxy(x,mask,p)
            row=dict(case=i,arm=arm,frames=len(x),**read_json(path.with_suffix(".json"))["stats"])
            row.update(zip(("psnr","ssim","mae","unobserved_mae"),q.mean(0).tolist()))
            row.update(late_psnr=q[-16:,0].mean(),proxy112=analytic[:,0].mean(),proxy56=analytic[:,1].mean(),
                       cold_s=float(a["seconds"]),backend_s=r["step_s"].sum(),warm_ms=r["step_s"][1:].mean()*1000)
            for cap in (8,16,32,64):
                row["psnr"+str(cap)]=q[:cap-1,0].mean()
            rows.append(row)
            frames.append((np.packbits(mask,axis=1),q,b["ms"],r["step_s"],analytic))
        print("FUSION_REPLAY",i+1,rows[-1]["psnr"],flush=True)
    table(out/"cases.csv",rows)
    arrays={k:np.concatenate(a) for k,a in zip(("mask","quality","action_ms","replay_s","proxy"),zip(*frames))}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("invalid export")
    np.savez_compressed(out/"frames.npz",**arrays)
    atomic_json(out/"backend.json",dict(gpu=gpu,jax=engine.jax.__version__,sha=sha256(out/"frames.npz"),
                order=digest(info["names"][:limit]),record=digest(record),arms=list(arms),n=limit))
    report_bundle(out,["revision.txt","torch.json","backend.json","cases.csv",*extras])
    atomic_json(out/"complete.json",dict(rows=len(rows),**read_json(out/"analysis_receipt.json")))
    print("FUSION_OK",len(rows),flush=True)


def reference_result(shared,n,src,arm):
    path=artifact(shared,"actions_"+arm,n)
    return fetch(artifact(shared,"replay_"+arm,n),digest([src,{},arm,sha256(path)]))


if __name__=="__main__":
    out,data,checkpoint=map(Path,sys.argv[1:4])
    step=sys.argv[4]
    if step=="cold":
        cold_starts(out,data,checkpoint)
    elif step=="actions":
        base,info=setup(out,data)
        actions(out,data,out,info,*policies(out,base,info),{},160)
    elif step=="back":
        _,info=setup(out,data)
        evaluate(out,data,checkpoint,out,info,REF,{},160)
    elif step in ("real1","real2","dist1","dist2","continue1"):
        from .fusion_bench import shared_info
        shared,info=shared_info(out,data)
        rec=chosen(out)
        run=read_json(out/"model_run.json")
        if run["arm"]!=step or run["shared"]!=digest(info):
            raise ValueError("selection source")
        evaluate(out,data,checkpoint,shared,info,[step],rec,run["limit"],
                 ("selected.json","curve.csv","model_run.json"))
    else:
        raise ValueError(step)
