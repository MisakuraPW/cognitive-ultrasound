"""Frozen score policy decomposed on training states, then rolled out independently."""
from pathlib import Path
import sys
import time
import numpy as np

from .fusion_eval import (locked, actions, policies, read, fetch, artifact, commit_array,
                          digest, atomic_json, read_json, sha256, bind, table, report_bundle,
                          reference_result, quality, chosen, SCORE, SHA)
from .fusion_bench import shared_info, sha_mask
from .cross_casl import replay
from .fusion_long import validate

PROJECTED=("b_U","b_g","alog_g")
D=np.abs(np.subtract.outer(np.arange(112),np.arange(112)))
SHARED="7a460f8d899c754d775ad37a2928bc0ee1962b4c3d4e446dd2aa69a3bea480cc"


def moments(b,w,s):
    """Exclude the diagonal before de-meaning. Retain uncentered logits for decisions."""
    b,w,s=(np.asarray(v,dtype=np.float64) for v in (b,w,s))
    x=np.log(s.clip(1e-9))
    x=x-x.mean(-1,keepdims=True)
    b=b-b.mean(-1,keepdims=True)
    w=w*(D!=0)
    w=(w-w.sum(-1,keepdims=True)/111)*(D!=0)
    if len(b)!=len(w) or b.shape!=s.shape or not np.isfinite(w).all():
        raise ValueError("invalid state")
    return dict(count=np.array(len(b)),sum_w=w.sum(0),square_w=(w*w).sum(0),
                xy=(x*b).sum(),xx=(x*x).sum(),yy=(b*b).sum())


def fit(parts):
    v={k:np.sum([p[k] for p in parts],axis=0) for k in parts[0]}
    n=int(v["count"])
    u=v["sum_w"]/n
    g=np.bincount(D.ravel(),weights=u.ravel())/np.bincount(D.ravel())
    a=float(v["xy"]/v["xx"])
    energy=v["square_w"].sum()
    stats=dict(n=n,a=a,g=g.tolist(),base_r2=float(a*v["xy"]/v["yy"]),
               W2=float(energy),offdiag_entries=n*112*111)
    for label,proj in (("U",u),("g",g[D])):
        loss=energy-n*np.square(proj).sum()
        stats[label+"_sse"]=float(loss)
        stats[label+"_explained"]=float(1-loss/energy)
    if not np.isfinite([a,*g,stats["base_r2"],stats["U_explained"],stats["g_explained"]]).all():
        raise FloatingPointError("bad moments")
    return dict(U=u,g=g,moment2=v["square_w"]/n),stats


def projection(out,data,shared,info,root,base,c,config):
    import torch
    from .hset_train import batch,rollout,packed
    from .hset import select
    model,p,heads=policies(out,base,info)
    score=heads["score"]
    parts=[]
    for i,name in enumerate(c["groups"]["train"][:64]):
        path=artifact(out,"moments",name)
        src=digest([config,i,name])
        stat=fetch(path,src)
        if stat is None:
            # Roll out the original chooser. The observer sees only its pre-action inputs/outputs.
            states=[]
            def capture(module,args,result):
                states.append(tuple(q.detach() for q in (*result,args[1])))
            x,pair,mask,obs,lengths=batch(root,c,data,[name],False,24,p.device)
            hook=score.selector.register_forward_hook(capture)
            try:
                rollout(model,score,x[0,:int(lengths[0])],(pair,mask,obs),name,p)
            finally:
                hook.remove()
            stat=moments(*(torch.cat(v).cpu().numpy() for v in zip(*states)))
            if int(stat["count"])!=int(lengths[0])-1:
                raise ValueError("missing decision")
            commit_array(path,stat,source=src)
        parts.append(stat)
        if not (i+1)%8:
            print("MOMENTS",i+1,flush=True)
    arrays,stats=fit(parts)
    cache=out/"matrices.npz"
    prior=fetch(cache,digest(config))
    if prior is None:
        commit_array(cache,arrays,source=digest(config))
    elif not all(np.array_equal(a,prior[k]) for k,a in arrays.items()):
        raise ValueError("moment drift")
    stats["matrices_sha"]=sha256(cache)
    atomic_json(out/"projection.json",stats)

    class Project:
        def __init__(self,key):
            self.key=key
            u=arrays["U"] if key=="b_U" else arrays["g"][D]
            self.pairs=torch.as_tensor(u,device=p.device,dtype=torch.float32)[None]
            self.assimilate=score.assimilate

        def plan(self,model,z):
            s=model.scores(packed(model,z))
            b=(stats["a"]*s.clamp_min(1e-9).log() if self.key=="alog_g"
               else score.selector(z,s)[0])
            return select(b,self.pairs)

    actions(out,data,shared,info,model,p,{k:Project(k) for k in PROJECTED},stats,64)


def pattern(mask):
    if mask.dtype!=bool or mask.shape[1]!=112 or not (mask.sum(1)==14).all():
        raise ValueError("actions")
    m=mask[1:]
    idx=np.flatnonzero(m).reshape(-1,14)%112
    gap=np.diff(idx,axis=1)
    return dict(lines=14,spacing6=float((gap==6).mean()),spacing=float(gap.mean()),
                **{f"lag{j}":float((m[j:]&m[:-j]).sum(1).mean()) for j in (1,2,3,4,8)})


def evaluate(out,data,cp,shared,info,config):
    from .student_casl import replay_engine
    if {f.relative_to(cp).as_posix():sha256(f) for f in cp.rglob("*") if f.is_file()}!=info["official"]:
        raise ValueError("official weights")
    stats=read_json(out/"projection.json")
    if stats["matrices_sha"]!=sha256(out/"matrices.npz"):
        raise ValueError("projection changed")
    expand=out.parent/"flow-student-belief-fusion-expand2-1978013"
    engines={}
    rows=[]
    start=time.perf_counter()
    for i,n in enumerate(info["names"][:64]):
        x,a,src=read(shared,data,n,info)
        keys=reference_result(shared,n,src,"f0")["keys"]
        for arm in ("f0","score",*PROJECTED):
            archived=arm in ("f0","score")
            path=artifact(shared if archived else out,"actions_"+arm,n)
            mask=fetch(path,digest([src,{} if archived else stats,arm]))["mask"]
            timing=read_json(path.with_suffix(".json"))["stats"]
            gaps=pattern(mask)
            for steps in (16,50):
                if archived:
                    r=(reference_result(shared,n,src,arm) if steps==50 else
                       fetch(artifact(expand,arm+"16",n),digest(["expand",src,arm,16,sha_mask(mask)])))
                    if r is None:
                        raise ValueError("missing fixed reference")
                    validate(x,a,mask,r)
                    q=quality(x,r)
                    dt=r["step_s"]
                else:
                    dest=artifact(out,arm+str(steps),n)
                    ident=digest([config,src,arm,stats,steps,sha_mask(mask)])
                    r=fetch(dest,ident)
                    if r is None:
                        if steps not in engines:
                            e=replay_engine(cp,steps)
                            e.jax.config.update("jax_default_matmul_precision","highest")
                            if "L20" not in e.jax.devices()[0].device_kind:
                                raise ValueError("paired L20 required")
                            engines[steps]=e
                        full=replay(engines[steps],x,a,mask)
                        validate(x,a,mask,full)
                        r=dict(keys=full["keys"],q=quality(x,full),dt=full["step_s"])
                        if not np.array_equal(r["keys"],keys):
                            raise ValueError("noise drift")
                        commit_array(dest,r,source=ident)
                    q,dt=r["q"],r["dt"]
                if (not np.array_equal(r["keys"],keys) or len(dt)!=len(x)-1
                    or not np.isfinite(q).all() or not np.isfinite(dt).all()):
                    raise ValueError("alignment")
                rows.append(dict(case=i,arm=arm,steps=steps,frames=len(x),mask_hash=sha_mask(mask),
                     psnr=q[:,0].mean(),ssim=q[:,1].mean(),mae=q[:,2].mean(),unobserved_mae=q[:,3].mean(),
                     action_ms=timing["action_ms"],p95_ms=timing["p95_ms"],steady_ms=1000*dt[1:].mean(),
                     reused=archived,**gaps))
        print("PROJECTION",i+1,time.perf_counter()-start,flush=True)
    if len(rows)!=640:
        raise ValueError("coverage")
    table(out/"cases.csv",rows)
    report_bundle(out,["projection.json","cases.csv","model_run.json","torch.json","revision.txt"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("PROJECTION_OK",len(rows))


if __name__=="__main__":
    out,data,cp=map(Path,sys.argv[1:4])
    shared,info=shared_info(out,data)
    root,base,c,_=locked(out,data)
    if digest(info)!=SHARED or chosen(out.parent/SCORE)["weights"]!=SHA:
        raise ValueError("frozen source mismatch")
    cfg=dict(arm="projection",shared=SHARED,score=SHA,fit=digest(c["groups"]["train"][:64]),
             fit_cap=24,order=digest(info["names"][:64]),steps=[16,50],revision=(out/"revision.txt").read_text().strip())
    bind(out,cfg)
    if sys.argv[4]=="actions":
        projection(out,data,shared,info,root,base,c,cfg)
    elif sys.argv[4]=="back":
        evaluate(out,data,cp,shared,info,cfg)
    else:
        raise ValueError("unknown stage")
