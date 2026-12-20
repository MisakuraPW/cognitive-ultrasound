"""Fixed acquisition/backbone transfer. Separate Torch and JAX entry processes."""
import sys,time
from pathlib import Path
import numpy as np
from .fusion_eval import (locked,bind,artifact,read,fetch,commit_array,read_json,
    digest,sha256,atomic_json,reference_result,SCORE,SHA,chosen,table,report_bundle,measurements)
from .fusion_bench import shared_info
from .belief_equation import matrices
from .predict_report import interval
from .hybrid_contract import sample

TIMES=(3,10,24,48)
MODES=("original","transfer","matched")
N=64


def inputs(out,data,tag):
    root,base,c,v=locked(out,data)
    shared,info=shared_info(out,data)
    old=out.parent/SCORE
    if (chosen(old)["weights"]!=SHA or tag not in ("f0","f2") or
        set(info["names"][:N])&set(c["groups"]["train"]+c["groups"]["test"]+v["cases"])):
        raise ValueError("cohort or checkpoint mismatch")
    arms=MODES+(("scale",) if tag=="f2" else ())
    return root,base,c,v,shared,info,old,arms


def adapt_scores(score,origin,dest):
    return ((score.clamp_min(1e-9).log()-origin[0])*(dest[1]/origin[1])+dest[0]).exp()


def fit_scale(net,start,device,p,torch):
    from .hset_train import from_cold,packed,Strategy,generator,process_noise,reveal
    # Common teacher masks and identical exogenous noise. No validation pixels.
    x,pair,mask,y=start
    rng=generator(device,"scale",4071)
    z=from_cold(net,(pair,mask[:,0],y[:,0]),rng)
    values=[]
    head=Strategy("original")
    for t in range(1,10):
        values.append(net.scores(packed(net,z)).clamp_min(1e-9).log())
        eps=process_noise(net,packed(net,z),rng)
        z=head.assimilate(net,z,reveal(x[:,t],mask[:,t]),mask[:,t],eps,p)
    s=torch.cat(values)
    result=[float(s.mean()),float(s.std(unbiased=False))]
    if not np.isfinite(result).all() or result[1]<1e-6:
        raise ValueError("degenerate score")
    return result


def train_actions(out,data,tag):
    import torch
    from .hset_train import (configure,load,environment,train,Strategy,rollout,from_cold,
        generator,packed,measure,depth_chart,BATCH,EPOCHS,TRAIN,DEV,joint)
    from .hset_fixed import Fixed
    from .predict_run import frozen,WEIGHTS
    from .student_protocol import read_case,frames_for
    from .hset import select
    root,base,c,v,shared,info,old,arms=inputs(out,data,tag)
    device=configure(False,3)
    nets=frozen(base,device)
    net=nets[tag]
    p=torch.as_tensor(matrices(np.asarray(info["kernel"]))[0]["joint"],device=device,dtype=torch.float64)
    data32=[]
    for n in c["groups"]["train"][:32]:
        a=read_case(root,c,data,"train",n)
        x=frames_for(data,"train",n)[:10,...,0]
        mask=a["mask"][:10]
        data32.append((x,a["posterior"][0],mask,np.where(mask[:,None],x,0.)))
    ts=[torch.as_tensor(np.stack(q),device=device) for q in zip(*data32)]
    with torch.no_grad():
        scales={k:fit_scale(nets[k],ts,device,p,torch) for k in ("f0","f2")}
    record=dict(revision=(out/"revision.txt").read_text().strip(),models=WEIGHTS,tag=tag,
                score=SHA,scale=scales,matched_log=[-5.,1.],epochs=EPOCHS,batch=BATCH,
                train=digest(c["groups"]["train"]),train_frames=TRAIN,dev=digest(v["cases"][:32]),
                dev_frames=DEV,criterion="min analytical recursive MSE",evaluation=digest(info["names"][:N]),
                arms=list(arms),times=list(TIMES),seed=4071,reference=digest(info),
                backend="single0 fp32 500/16",particles=4,nfe=2,lines=14)
    bind(out,record)
    atomic_json(out/"torch.json",environment(device))
    def head(target=None,legacy=False):
        h=Strategy("score").to(device)
        if legacy:
            h.load_state_dict(load(old/"selected.pt"),strict=True)
        if target is not None:
            h.selector.register_forward_pre_hook(
                lambda module,args:(args[0],adapt_scores(args[1],scales[tag],target)))
        return h
    torch.manual_seed(4071)
    matched=head(record["matched_log"])
    if not (out/"selected.json").exists():
        train(out,root,c,v,data,record,net,matched,p,device)
    sel=chosen(out)
    matched.load_state_dict(load(out/"selected.pt"))
    heads=dict(original=Strategy("original"),transfer=head(legacy=True).eval(),matched=matched.eval())
    if tag=="f2":
        heads["scale"]=head(scales["f0"],True).eval()
    with torch.no_grad():
        for i,n in enumerate(info["names"][:N]):
            x,a,src=read(shared,data,n,info)
            key=digest([src,sel])
            f=artifact(out,"fm",n)
            if fetch(f,key) is not None:
                continue
            xx=torch.as_tensor(x[...,0],device=device)
            truth=depth_chart(xx[1:])
            init=[torch.as_tensor(q[None],device=device) for q in
                  (a["resume_posterior_samples"][...,-1],a["mask"],a["measurement"][...,0])]
            forced=reference_result(shared,n,src,"f0")["masks"]
            force=torch.as_tensor(forced,device=device)
            z,_,_=rollout(net,heads["original"],xx,init,n,p,forced=force)
            prev=torch.cat([from_cold(net,init,generator(device,n,"online")),z[:-1]])
            if len(x)<=max(TIMES):
                raise ValueError("locked timing mismatch")
            pre=prev[[t-1 for t in TIMES]]
            target=truth[[t-1 for t in TIMES]]
            scores=net.scores(packed(net,pre))
            result=dict(forced_state=measure(z,truth,~force[1:]).cpu().numpy(),
                        history=forced,log_score=scores.clamp_min(1e-9).log().mean(-1).cpu().numpy())
            extra=dict(empirical=Fixed(p,1.))
            for label,h in heads.items():
                if h.selector is None:
                    continue
                b,w=h.selector(pre,scores)
                # Fixed distance component alone, base alone, and base plus content-only.
                off=h.selector.offset[h.selector.distance][None].expand_as(w)
                for mode,part in (("base",0*w),("distance",off),("content",w-off)):
                    extra[label+"_"+mode]=select(b,part)[0]
            for label,h in {**heads,**extra}.items():
                plan=h if torch.is_tensor(h) else h.plan(net,pre)[0]
                result["plan_"+label]=plan.cpu().numpy()
                # Only offline labels see the target.
                mu=pre.mean(1)
                inc=joint(mu,xx[list(TIMES)]*plan[:,None],plan,p)
                e=target-mu
                result["gain_"+label]=(1-(e-inc).square().mean((1,2))/e.square().mean((1,2)).clamp_min(1e-12)).cpu().numpy()
            for label,h in heads.items():
                timing=[]
                z,m,_=rollout(net,h,xx,init,n,p,timings=timing)
                result["mask_"+label]=m.cpu().numpy()
                if tag=="f0" and label in ("original","transfer"):
                    ref=reference_result(shared,n,src,"f0" if label=="original" else "score")
                    result["archive_overlap_"+label]=(ref["masks"]&result["mask_"+label]).sum(1)
                result["ms_"+label]=np.array(timing)
                result["state_"+label]=measure(z,truth,~m[1:]).cpu().numpy()
                result["same_"+label]=measure(z,truth,~(m[1:]|force[1:])).cpu().numpy()
            if not all(np.isfinite(q).all() for q in result.values()):
                raise ValueError("invalid online state")
            commit_array(f,result,source=key)
            print("PAIR_FM",tag,i+1,len(x),flush=True)


def one_branch(engine,ref,x,t,m):
    # Rebuild the same three-slot FIFO and take a single step, never feed it back.
    prior=ref["windows"][t-1]
    history=ref["masks"]
    buf=np.stack([sample(x[j],history[j])[...,0] for j in range(t-3,t)],-1)
    mask=np.broadcast_to(np.stack([history[t-2],history[t-1],m],-1)[None],buf.shape).astype("f")
    y=sample(x[t],m)
    w,_,_,key,k=engine.kernel(prior,buf,mask,ref["keys"][t-1],y,m.astype("f"))
    np.testing.assert_array_equal(k,ref["particle_keys"][t-1])
    np.testing.assert_array_equal(key,ref["keys"][t] if t<len(x)-1 else ref["final_seed"])
    return np.where(y!=0,y,np.asarray(w)[...,-1:])


def metric(x,y,m):
    return measurements(x,y,np.broadcast_to(m[None,:,None],x.shape))


def back(out,data,checkpoint,tag):
    from .recon_single import SingleReplay,compare
    root,base,c,v,shared,info,old,arms=inputs(out,data,tag)
    if {f.relative_to(checkpoint).as_posix():sha256(f) for f in checkpoint.rglob("*") if f.is_file()}!=info["official"]:
        raise ValueError("official weights")
    sel=chosen(out)
    engine=SingleReplay(checkpoint,16)
    cases,branches=[],[]
    start=time.monotonic()
    for i,n in enumerate(info["names"][:N]):
        x,a,src=read(shared,data,n,info)
        f=artifact(out,"fm",n)
        fm=fetch(f,digest([src,sel]))
        output=artifact(out,"scored",n).with_suffix(".json")
        key=digest([src,sha256(f),sel])
        if not output.exists():
            def replay(m):
                y=np.where(m[:,None,:,None],x,np.float32(0))
                r=engine.run(a,m,y)
                return dict(**r,masks=m)
            ref=replay(fm["history"])
            if i==0:
                m=ref["masks"][:6]
                audit=compare(engine,a,m,np.where(m[:,None,:,None],x[:6],np.float32(0)))
                atomic_json(out/"alignment.json",audit)
                print("PAIR_ALIGN",max(q["max_abs"] for q in audit),flush=True)
            old_keys=reference_result(shared,n,src,"f0")["keys"]
            np.testing.assert_array_equal(old_keys,ref["keys"])
            values=[]
            for label in arms:
                masks=fm["mask_"+label]
                r=ref if np.array_equal(masks,ref["masks"]) else replay(masks)
                np.testing.assert_array_equal(r["keys"],old_keys)
                q=[metric(u,v,m) for u,v,m in zip(x[1:],r["images"][1:],masks[1:])]
                row=dict(case=i,arm=label,warm=len(q),psnr_late=np.mean([v["psnr"] for v in q[-16:]]),
                         action_ms=np.mean(fm["ms_"+label][1:]),sync_ms=np.mean(r["step_s"][1:])*1000,
                         first_s=r["step_s"][0],log_s=np.mean(fm["log_score"]))
                row.update({k:np.mean([v[k] for v in q]) for k in q[0]})
                for name,prefix in (("own","state_"+label),("common","same_"+label),("forced","forced_state")):
                    for j,k in enumerate(("mae","crps","sd")):
                        row[name+"_"+k]=fm[prefix][:,j].mean()
                        row[name+"_late_"+k]=fm[prefix][-16:,j].mean()
                if "archive_overlap_"+label in fm:
                    row["archive_lines"]=fm["archive_overlap_"+label][1:].mean()
                values.append(row)
            trials=[]
            for j,t in enumerate(TIMES):
                options={k[5:]:v[j] for k,v in fm.items() if k.startswith("plan_")}
                options["history"]=ref["masks"][t]
                free=~np.stack(list(options.values())).any(0)
                cache={}
                for label,m in options.items():
                    if m.sum()!=14: raise ValueError("plan")
                    if m.tobytes() not in cache:
                        cache[m.tobytes()]=one_branch(engine,ref,x,t,m)
                    y=cache[m.tobytes()]
                    if label=="history":
                        np.testing.assert_allclose(y,ref["images"][t],rtol=2e-4,atol=2e-4)
                    trials.append(dict(case=i,t=t,arm=label,proxy=float(fm["gain_"+label][j]) if label!="history" else None,
                        common_mae=abs(y-x[t])[:,free].mean(),columns=" ".join(map(str,np.flatnonzero(m))),
                        **metric(x[t],y,m)))
            atomic_json(output,dict(key=key,values=values,trials=trials))
        saved=read_json(output)
        if saved["key"]!=key: raise ValueError("stale case")
        cases.extend(saved["values"])
        branches.extend(saved["trials"])
        print("PAIR_BACK",tag,i+1,round(time.monotonic()-start,1),flush=True)
    summary={}
    for label in arms:
        group=[r for r in cases if r["arm"]==label]
        if len(group)!=N: raise ValueError("partial")
        base=[r for r in cases if r["arm"]=="original"]
        summary[label]={k:interval([r[k]-b[k] for r,b in zip(group,base)]) for k in
            ("psnr","ssim","unobserved_mae","own_crps","psnr_late")}
    atomic_json(out/"summary.json",dict(vs_original=summary,device=engine.jax.devices()[0].device_kind,
                                      back_s=time.monotonic()-start))
    table(out/"cases.csv",cases)
    table(out/"branches.csv",branches)
    report_bundle(out,["alignment.json","cases.csv","branches.csv","model_run.json","summary.json","torch.json","selected.json","curve.csv","revision.txt"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("PAIR_OK",tag,len(cases),len(branches))

if __name__=="__main__":
    out,data,ckpt=map(Path,sys.argv[1:4])
    tag,phase=sys.argv[4:]
    if phase=="fm": train_actions(out,data,tag)
    elif phase=="back": back(out,data,ckpt,tag)
    else: raise ValueError(phase)
