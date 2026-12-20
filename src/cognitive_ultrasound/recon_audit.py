"""Forensics on the same two prerecorded mask trajectories as job 2009050."""
import inspect
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import sys
import numpy as np
from .recon_single import SingleReplay
from .fusion_bench import shared_info
from .fusion_eval import read, reference_result, sha256, atomic_json, table, report_bundle


def difference(left,right):
    u,v=map(np.asarray,(left,right))
    if u.shape!=v.shape or not np.isfinite([u,v]).all():
        raise ValueError("invalid comparison")
    d=np.abs(u-v)
    return dict(peak=float(d.max()),mae=float(d.mean()),
                bad=int((d>2e-4+2e-4*np.abs(v)).sum()))


def prefix(row,name,x,y):
    row.update({name+"_"+k:v for k,v in difference(x,y).items()})


def next_inputs(buf,mask,y,m):
    return np.concatenate([buf[...,1:],y],-1),np.concatenate(
        [mask[...,:2],np.broadcast_to(m[None,:,None],y.shape)],-1).astype('f')


def trace_functions(model,steps):
    # Capture the actual scan body including guidance and warm initialization.
    # Separate compilation from the uninstrumented comparison, no timing claims.
    import jax
    import jax.numpy as jnp
    import keras
    from zea.func import split_seed
    reverse=model.reverse_conditional_diffusion
    original=jax.lax.fori_loop
    def capture(lo,hi,body,init,*a,**kw):
        if not (isinstance(init,tuple) and len(init)==3 and
                getattr(init[0],"shape",None)==(1,112,112,3) and hi-lo==steps):
            return original(lo,hi,body,init,*a,**kw)
        def step(state,i):
            nxt=body(i,state)
            return nxt,(nxt[0],nxt[1])
        last,(noise,pred)=jax.lax.scan(step,init,jnp.arange(lo,hi,dtype=jnp.int32))
        return last[0],(init[0],noise,pred),last[2]
    def single(hist,key,y,m):
        key1,key2=split_seed(key,2)
        eps=keras.random.normal((1,112,112,3),seed=key1)
        args=dict(measurements=y[None],mask=m[None],initial_noise=eps,
                  diffusion_steps=500,initial_step=450,initial_samples=hist[None],
                  omega=10,seed=key2,track_progress_type=None)
        if steps==50:
            # Zea imports its fori_loop into the native function's globals.
            with patch.dict(inspect.unwrap(reverse).__globals__,{"fori_loop":capture}):
                x,noise,pred=reverse(**args)
        else:
            with patch.object(jax.lax,"fori_loop",capture):
                x,noise,pred=reverse(**args)
        return eps,x,noise,pred
    return jax.jit(single),jax.jit(jax.vmap(single,in_axes=(0,0,None,None)))


def trace_pair(fn,h,keys,y,m,actual,dual):
    left=fn[0](h[0],keys[0],y,m)
    right=fn[1](h,keys,y,m)
    a,b=[np.asarray(v) for v in left],[np.asarray(v[0]) for v in right]
    np.testing.assert_array_equal(a[0],b[0])
    return dict(epsilon=difference(a[0],b[0]),initial=difference(a[1],b[1]),
                clean=[difference(x,y) for x,y in zip(a[3],b[3],strict=True)],
                noisy=[difference(x,y) for x,y in zip(a[2],b[2],strict=True)],
                vs_single=difference(a[3][-1,0],actual),vs_dual=difference(b[3][-1,0],dual))


def audit(engine,cold,masks,obs,steps,arm,fn):
    from zea.func import split_seed
    r=engine.run(cold,masks,obs)
    ref=engine.reference
    ref.adapter.restore(cold)
    rows=[]
    traces={}
    high=-1
    for t,(y,m) in enumerate(zip(obs[1:],masks[1:],strict=True),1):
        pre=ref.adapter.clone()
        buf=np.asarray(pre.measurement_buffer.buffer)
        mask=np.asarray(pre.mask)
        key=pre.seed
        h=np.asarray(pre.posterior_samples)
        ky,_,after=split_seed(key,3)
        keys=split_seed(ky,2)
        np.testing.assert_array_equal(key,r["keys"][t-1])
        np.testing.assert_array_equal(keys[0],r["particle_keys"][t-1])
        newbuf,newmask=next_inputs(buf,mask,y,m)
        ref.adapter.force_lines(np.flatnonzero(m))
        np.testing.assert_array_equal(newmask,ref.adapter.state.mask)
        im,*_=ref.step(y,m)
        end=ref.adapter.state
        window=np.asarray(end.posterior_samples)[0]
        np.testing.assert_array_equal(newbuf,end.measurement_buffer.buffer)
        np.testing.assert_array_equal(newmask[...,1:],end.mask[...,:2])
        np.testing.assert_array_equal(end.seed,after)
        np.testing.assert_array_equal(im,np.where(y!=0,y,window[...,-1:]))
        # Independently reset the first particle to the official prestate at every frame.
        out,b,ma,k,k0=engine.kernel(h[0],buf,mask,key,y,m.astype('f'))
        np.testing.assert_array_equal(b,newbuf)
        np.testing.assert_array_equal(ma[...,:2],end.mask[...,:2])
        np.testing.assert_array_equal(k,after)
        np.testing.assert_array_equal(k0,keys[0])
        row=dict(steps=steps,arm=arm,t=t)
        prefix(row,'forced',out,window)
        prefix(row,'recursive',r['windows'][t],window)
        prefix(row,'projected',r['images'][t],im)
        prefix(row,'pre',r['windows'][t-1],h[0])
        if t==1:
            np.testing.assert_array_equal(out,r["windows"][t])
        if t in (1,len(masks)-1):
            # Only change particle 1. Particle 0 is read before the next action.
            ref.adapter.state=replace(pre,posterior_samples=pre.posterior_samples.at[1].set(-pre.posterior_samples[1]))
            ref.step(y,m,force=True)
            other=np.asarray(ref.adapter.state.posterior_samples)
            row["other0"]=difference(other[0],window)['peak']
            row["other1"]=difference(other[1],end.posterior_samples[1])['peak']
            ref.adapter.state=end
        else:
            row.update(other0=None,other1=None)
        if row['forced_peak']>high:
            high=row['forced_peak']
            worst=(t,h,keys,newbuf,newmask,np.asarray(out),window)
        if t==1:
            first=worst
        rows.append(row)
    np.testing.assert_array_equal(ref.adapter.state.seed,r["final_seed"])
    for rec in [first,worst]:
        t,*args=rec
        if str(t) not in traces:
            traces[str(t)]=trace_pair(fn,*args)
    return rows,traces

def main(out,data,checkpoint):
    shared,info=shared_info(out,data)
    if {f.relative_to(checkpoint).as_posix():sha256(f) for f in checkpoint.rglob("*") if f.is_file()}!=info["official"]:
        raise ValueError("CASL weights")
    rows=[]
    stats={}
    details={}
    for steps in (16,50):
        engine=SingleReplay(checkpoint,steps)
        adapter=engine.reference.adapter
        posterior=inspect.unwrap(adapter.agent.recover).keywords["posterior_sample"]
        args=inspect.getclosurevars(posterior).nonlocals
        model=args["model"]
        config=args["agent_config"].diffusion_inference
        if (config.initial_step,config.num_steps,config.guidance_kwargs.omega)!=(450,500,10):
            raise ValueError("inference config")
        if steps!=adapter.variant.get("inference_steps",50) or steps!=adapter.variant.get("guidance_steps",50):
            raise ValueError("warm integration")
        fn=trace_functions(model,steps)
        for i,arm in enumerate(("f0","score")):
            n=info["names"][i]
            x,cold,src=read(shared,data,n,info)
            masks=reference_result(shared,n,src,arm)["masks"][:(64 if steps==16 else 9)]
            obs=np.where(masks[:,None,:,None],x[:len(masks)],np.float32(0))
            label=f"{arm}_{steps}"
            print("AUDIT_START",label,flush=True)
            rr,trace=audit(engine,cold,masks,obs,steps,arm,fn)
            if any(len(item["clean"])!=steps for item in trace.values()):
                raise ValueError("DPS count drift")
            details[label]=trace
            rows+=rr
            stats[label]=dict(variant=adapter.variant,max_t=float(model.max_t),
                frames=len(rr),**{k:max(v[k] for v in rr if v[k] is not None)
                    for k in ("forced_peak","recursive_peak","projected_peak","other0","other1")},
                forced_failed=sum(v['forced_bad']>0 for v in rr),
                recursive_failed=sum(v['recursive_bad']>0 for v in rr))
            table(out/"frames.csv",rows)
            atomic_json(out/"trace.json",details)
            atomic_json(out/"audit.json",stats)
            print("AUDIT_ARM",label,stats[label],flush=True)
    report_bundle(out,["audit.json","frames.csv","trace.json","revision.txt"])
    print("AUDIT_DONE",len(rows),flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
