"""FP32 engineering screen. Force only archived actions, never condition CASL on FM."""
from dataclasses import replace
from pathlib import Path
import time,sys
import numpy as np
from .fusion_bench import shared_info
from .fusion_eval import (read,artifact,fetch,sha256,digest,atomic_json,official,quality,
                          report_bundle,table,policies,read_json)
from .hybrid_contract import sample
from .delayed_casl import project

ARMS=("f0","score")
now=time.perf_counter


def cases(shared,data,info,count,cap):
    for i,n in enumerate(info["names"][:count]):
        x,a,src=read(shared,data,n,info)
        masks={}
        for arm in ARMS:
            masks[arm]=fetch(artifact(shared,"actions_"+arm,n),digest([src,{},arm]))["mask"][:cap]
            if not (masks[arm].sum(1)==14).all() or not np.array_equal(masks[arm][0],a["mask"]):
                raise ValueError("budget or cold")
        yield (i,n,x[:cap],a,masks)


def vectorized(engine):
    jax=engine.jax
    def one(s,y,h):
        mask=s.mask.at[...,-1].set(jax.numpy.broadcast_to(h,(112,112)))
        return engine.adapter.agent.recover(y,replace(s,mask=mask,selected_lines=h))
    return jax.jit(jax.vmap(one))


def differences(a,b):
    if set(a)!=set(b):
        raise ValueError("state")
    bitwise=close=discrete=True
    maximum=0.
    for k,v in a.items():
        v,w=np.asarray(v),np.asarray(b[k])
        if v.shape!=w.shape or not np.isfinite(v).all() or not np.isfinite(w).all():
            raise ValueError(k)
        exact=v.dtype==w.dtype and v.tobytes()==w.tobytes()
        bitwise &= exact
        if k in ("mask","selected_lines","seed","buffer","keys","forced"):
            discrete &= exact
        else:
            close &= np.allclose(v,w,rtol=2e-4,atol=2e-4)
            maximum=max(maximum,float(np.max(abs(v.astype(float)-w))))
    return dict(bits=bool(bitwise),tolerance=bool(close and discrete),discrete=bool(discrete),maximum=maximum)


def state(s):
    result=dict(buffer=s.measurement_buffer.buffer)
    for k in ("seed","mask","selected_lines","posterior_samples","saliency_map","belief_distribution"):
        if getattr(s,k) is not None:
            result[k]=getattr(s,k)
    return {k:np.asarray(v) for k,v in result.items()}


def group(engine,fn,items,arm,width):
    # Each real stream terminates at its own frame count. Regroup without padding.
    jax=engine.jax
    states={}
    images={}
    seeds={}
    for i,n,x,a,m in items:
        engine.adapter.restore(a)
        states[i]=engine.adapter.clone()
        images[i]=[a["prediction"]]
        seeds[i]=[]
    jax.block_until_ready(states)
    start=now()
    first=None
    previous=None
    for t in range(1,max(len(r[2]) for r in items)):
        active=[r for r in items if t<len(r[2])]
        ids=[r[0] for r in active]
        masks=np.stack([r[4][arm][t] for r in active])
        y=np.stack([sample(r[2][t],h) for r,h in zip(active,masks)])
        if width==1:
            engine.adapter.state=states[ids[0]]
            seeds[ids[0]].append(engine.adapter.state.seed)
            raw,_,_,_=engine.step(y[0],masks[0],force=True,collect_action=True)
            jax.block_until_ready(engine.adapter.state)
            states[ids[0]]=engine.adapter.state
            images[ids[0]].append(raw)
        else:
            if previous!=ids:
                if previous is None:
                    s=jax.tree_util.tree_map(lambda *a:jax.numpy.stack(a),*(states[i] for i in ids))
                else:
                    s=jax.tree_util.tree_map(lambda a:a[np.array([previous.index(i) for i in ids])],s)
                previous=ids
            keys=s.seed
            raw,s=fn(s,y,masks.astype(np.float32))
            jax.block_until_ready((raw,s))
            pred=project(np.asarray(raw),y,masks,official=True)
            for j,i in enumerate(ids):
                images[i].append(pred[j])
                seeds[i].append(keys[j])
                if t+1==len(active[j][2]):
                    states[i]=jax.tree_util.tree_map(lambda a:a[j],s)
        if t==1:
            first=now()-start
    jax.block_until_ready((states,seeds))
    elapsed=now()-start
    result={}
    for i,n,x,a,m in items:
        result[i]=dict(**state(states[i]),images=np.stack(images[i]),keys=np.stack(seeds[i]),forced=m[arm])
    return result,first,elapsed


def runjax(out,data,checkpoint):
    shared,info=shared_info(out,data)
    start=now()
    e=official(checkpoint,info)
    fn=vectorized(e)
    meta=dict(device=e.jax.devices()[0].device_kind,load_s=now()-start,fp32="highest",
              shared=digest(info),warm=50,reference="1977700",compile_and_first={})
    rows=[]
    timings=[]
    widths=[1,2,4]
    for phase,count,cap in [("small",4,17),("long",15,64)]:
        items=list(cases(shared,data,info,count,cap))
        if phase=="small":
            for w in widths:
                _,first,wall=group(e,fn,[(i,n,x[:3],a,m) for i,n,x,a,m in items[:w]],"f0",w)
                meta["compile_and_first"][str(w)]=[first,wall]
        for arm in ARMS:
            ref={}
            for w in widths:
                total=0.
                initial=[]
                for j in range(0,count,w):
                    subset=items[j:j+w]
                    got,first,wall=group(e,fn,subset,arm,w)
                    initial.append(first)
                    total+=wall
                    for i,n,x,a,m in subset:
                        if w==1:
                            ref[i]=got[i]
                        value=got[i]
                        diff=differences(ref[i],value)
                        if not np.array_equal(value["keys"],ref[i]["keys"]):
                            raise ValueError("RNG drift")
                        q=quality(x,dict(images=value["images"],masks=m[arm]))
                        rows.append(dict(case=i,phase=phase,arm=arm,width=w,frames=len(x)-1,
                                cold=float(a["seconds"]),psnr=q[:,0].mean(),ssim=q[:,1].mean(),
                                mae=q[:,2].mean(),image_max=abs(value["images"]-ref[i]["images"]).max(),**diff))
                stats=e.jax.devices()[0].memory_stats() or {}
                frames=sum(len(r[2])-1 for r in items)
                timings.append(dict(phase=phase,arm=arm,width=w,frames=frames,s=total,
                    first_ms=np.mean(initial)*1000,ms=total/frames*1000,peak=stats.get("peak_bytes_in_use")))
                print("VMAP",timings[-1],flush=True)
                table(out/"vmap.csv",rows)
                table(out/"timing.csv",timings)
        if phase=="small":
            costs={w:sum(t["s"] for t in timings if t["width"]==w) for w in widths}
            widths=[1]+[w for w in (2,4) if costs[1]/costs[w]>1.1]
            if len(widths)==1:
                break
    atomic_json(out/"jax.json",meta)


def capture_select(scores,pairs):
    import torch
    used=torch.zeros_like(scores,dtype=torch.bool)
    for _ in range(14):
        j=scores.masked_fill(used,-torch.inf).argmax(1,keepdim=True)
        used.scatter_(1,j,True)
        scores=scores+pairs.gather(1,j[:,:,None].expand(-1,1,112)).squeeze(1)
    return used


def rungraph(out,data):
    import torch
    from .predict_core import generator,process_noise,packed,reveal,tick
    from .hset_train import from_cold
    from .belief_lock import locked
    shared,info=shared_info(out,data)
    model,p,heads=policies(out,locked(out,data)[1],info)
    device=p.device
    rows=[]
    with torch.no_grad(),torch.cuda.stream(torch.cuda.Stream()):
        items=list(cases(shared,data,info,15,64))
        for arm in ARMS:
            head=heads[arm]
            def step(z,y,m,eps):
                v=head.assimilate(model,z,y,m,eps,p)
                if arm=="score" and torch.cuda.is_current_stream_capturing():
                    return v,capture_select(*head.selector(v,model.scores(packed(model,v))))
                return v,head.plan(model,v)[0]
            static=None
            for i,n,x,a,masks in items:
                x=torch.as_tensor(x[...,0],device=device)
                init=[torch.as_tensor(q[None],device=device) for q in
                     (a["resume_posterior_samples"][...,-1],a["mask"],a["measurement"][...,0])]
                for mode in (("eager",) if arm=="f0" else ("eager","graph")):
                    rng=generator(device,n,"online")
                    start=tick(device)
                    z=from_cold(model,init,rng)
                    m=head.plan(model,z)[0]
                    acts=[init[1][0].cpu(),m[0].cpu()]
                    cold=tick(device)-start
                    times=[]
                    states=[]
                    for t in range(1,len(x)):
                        y=reveal(x[t:t+1],m)
                        capture=0. if arm=="f0" else (capture if static is not None else 0.)
                        if static is None and arm=="score":
                            tmp=process_noise(model,packed(model,z),generator(device,"capture"))
                            static=[q.clone() for q in (z,y,m,tmp)]
                            mark=tick(device)
                            for _ in range(4):
                                step(*static)
                            graph=torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                                result=step(*static)
                            graph.replay()
                            capture=tick(device)-mark
                            torch.cuda.reset_peak_memory_stats()
                        mark=tick(device)
                        eps=process_noise(model,packed(model,z),rng)
                        if mode=="eager":
                            z,m=step(z,y,m,eps)
                        else:
                            for dest,src in zip(static,(z,y,m,eps)):
                                dest.copy_(src)
                            graph.replay()
                            z,m=result
                        proposal=m[0].cpu()
                        end=tick(device)
                        if t+1<len(x):
                            acts.append(proposal)
                            times.append((end-mark)*1000)
                        states.append(z.clone())
                    stack=torch.stack(states)
                    if not torch.isfinite(stack).all():
                        raise ValueError("graph state")
                    if mode=="eager":
                        ref=stack
                    same=np.array_equal(torch.stack(acts).numpy(),masks[arm])
                    if mode=="eager" and not same:
                        raise ValueError("eager drift")
                    rows.append(dict(case=i,arm=arm,mode=mode,exact_actions=same,exact_state=torch.equal(stack,ref),
                          maximum=float((stack-ref).abs().max()),ms=np.mean(times),p95=np.quantile(times,.95),
                          cold_ms=cold*1000,capture_s=capture,peak=torch.cuda.max_memory_allocated()))
                print("ONLINE",arm,i,rows[-1],flush=True)
    table(out/"online.csv",rows)


if __name__=="__main__":
    out,data,checkpoint=map(Path,sys.argv[1:4])
    if sys.argv[4]=="jax":
        runjax(out,data,checkpoint)
    elif sys.argv[4]=="repair":
        rungraph(out,data)
        report_bundle(out,["revision.txt","torch.json","online.csv"])
        atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
        print("GRAPH_OK",flush=True)
    else:
        try:
            rungraph(out,data)
            extra=["online.csv","torch.json"]
        except Exception as error:
            import traceback
            traceback.print_exc()
            atomic_json(out/"graph_failure.json",dict(error=repr(error)))
            extra=["graph_failure.json"]
        report_bundle(out,["revision.txt","jax.json","vmap.csv","timing.csv",*extra])
        atomic_json(out/"complete.json",dict(graph="online.csv" in extra,**read_json(out/"analysis_receipt.json")))
        print("ENGINE_OK",extra,flush=True)
