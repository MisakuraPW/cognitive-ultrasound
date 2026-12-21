"""Frozen single-particle short-window replay. Four new paths, two existing controls."""
import inspect,sys
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from .recon_bank import bank,item,read,bind,read_json,sha256,digest,atomic_json,fetch
from .fusion_bench import shared_info
from .phase3_readout import raw,table,report_bundle
from .rb_metrics import metrics
from .recon_single import SingleReplay
from .coupled_solver import blend
from .preparation.sampling import warm_solver

ARCH="560e80d0fabd43c039a07611b0c85f7eabbc296f4356b88c0d7238fb50d991b8"
ARMS=("mean8","response8","projection8","project_mean8")


def inject(image,low,amount,increment,xp):
    # FM only shifts the mean of a pair in the newest slot.
    z=image[...,-1].reshape(*image.shape[:-3],56,2,112)
    anchor=low+z.mean(-2) if increment else low
    return blend(image,anchor,amount,xp)


def hint(image,target,arm,xp):
    if arm=="bf8":
        # Both full-resolution components, current slot only.
        newest=image[...,-1]
        return xp.concatenate((image[...,:2],(newest+.25*(target-newest))[...,None]),axis=-1)
    return inject(image,target,.25 if arm=="mean8" else 1.,arm=="response8",xp)


def project_step(x,clean,y,m,signal,noise,s2,n2,last,xp):
    adjusted=xp.where(m!=0,y,clean)
    eps=(x-signal*adjusted)/xp.maximum(noise,1.e-7)
    return xp.where(last,adjusted,s2*adjusted+n2*eps)


def kernel(engine,arm):
    jax=engine.jax
    import jax.numpy as jnp
    from zea.func import split_seed
    import keras
    agent=engine.reference.adapter.agent
    posterior=inspect.unwrap(agent.recover).keywords["posterior_sample"]
    model=inspect.getclosurevars(posterior).nonlocals["model"]

    def one(history,y,m,key,low):
        k1,k2=split_seed(key,2)
        eps=keras.random.normal(shape=(1,112,112,3),seed=k1)
        if arm in ("mean8","response8","bf8"):
            start=hint(history,low,arm,jnp)
            return warm_solver(model,y[None],eps,500,start[None],450,k2,
                    dict(inference_steps=8,guidance_steps=8),dict(mask=m[None],omega=10))[0]
        base=jnp.ones((1,1,1,1))*model.max_t
        x=model.prepare_schedule(base,eps,history[None],450,model.max_t/500)
        dt=model.max_t*50/500/8
        def step(i,x):
            t=base-450*(model.max_t/500)-dt*i
            noise,signal=model.diffusion_schedule(t)
            n2,s2=model.diffusion_schedule(jnp.maximum(t-dt,0))
            _,clean=model.denoise(x,noise,signal,training=False)
            if arm=="project_mean8":
                clean=inject(clean,low,.05,False,jnp)
            return project_step(x,clean,y[None],m[None],signal,noise,s2,n2,i==7,jnp)
        return jax.lax.fori_loop(0,8,step,x)[0]
    return jax.jit(one)


def restore_windows(old,key,src,m,a,y,i):
    tag=digest([src,raw(m),raw(y),raw(key)])
    records={}
    for k in (8,16):
        p=old/"windows"/str(k)/f"{i:03d}.npz"
        r=fetch(p,digest([digest(read_json(old/"protocol.json")),tag,k]))
        if r is None:raise ValueError("unverified readout")
        np.testing.assert_array_equal(r["windows"][0],a["resume_posterior_samples"][0])
        np.testing.assert_array_equal(r["keys"],key)
        records[k]=r,read_json(p.with_suffix(".json"))
    np.testing.assert_array_equal(records[8][0]["particle_keys"],records[16][0]["particle_keys"])
    return records


def replay(fun,b,cold,keys):
    from .recon_bank import windows
    y,m,_=windows(b["y"],b["mask"])
    mu=b["bf"] if fun[0]=="bf8" else b["z"].mean(1)
    history=cold["resume_posterior_samples"][0]
    images=[history[...,-1]]
    dt=[]
    for t,key in enumerate(keys,1):
        start=clock()
        measured=np.ascontiguousarray(y[t].transpose(1,2,0))
        mask=np.broadcast_to(m[t].T[None],measured.shape).astype("f")
        low=mu[t] if fun[0]!="response8" else b["response"][t]
        history=np.asarray(fun[1](history,measured,mask,key,low))
        dt.append(clock()-start)
        if history.dtype!=np.float32 or not np.isfinite(history).all():raise FloatingPointError(t)
        images.append(history[...,-1])
    return np.stack(images),np.array(dt)


def main(out,data,checkpoint,job):
    root,metadata,index,seal=bank(out,job)
    shared,info=shared_info(out,data)
    old=out.parent/"phase3-readout-2009130"
    if (metadata["eval_source"]!=digest(info) or sha256(old/"protocol.json")!=ARCH or
        {p.relative_to(checkpoint).as_posix():sha256(p) for p in checkpoint.rglob("*") if p.is_file()}!=info["official"]):
        raise ValueError("reference mismatch")
    lock=dict(revision=(out/"revision.txt").read_text().strip(),seal=seal,bank=job,
              source=ARCH,arms=list(ARMS),mean=.25,response=1.,per_step=.05,steps=8)
    bind(out,lock)
    start=clock()
    eng=SingleReplay(checkpoint,8)
    device=eng.jax.devices()[0].device_kind
    kernels={arm:kernel(eng,arm) for arm in ARMS}
    from zea.func import split_seed
    jax=eng.jax
    @jax.jit
    def keys(k):
        def step(s,_):
            first,_,nxt=split_seed(s,3)
            return nxt,(s,split_seed(first,2)[0])
        return jax.lax.scan(step,k,None,length=63)[1]
    rows=[]
    for i,n in enumerate(metadata["groups"]["eval"]):
        p=out/"cases"/f"{i:03d}.json"
        identity=digest([lock,index["eval"][i]])
        if not p.exists():
            b=item(root,index,"eval",i)
            x,cold,src=read(shared,data,n,info)
            m=b["mask"]
            np.testing.assert_array_equal(x[...,0],b["label"])
            kj,kp=keys(cold["resume_seed"])
            archived=restore_windows(old,np.asarray(kj)[:len(m)-1],src,m,cold,b["y"][...,None],i)
            np.testing.assert_array_equal(np.asarray(kp)[:len(m)-1],archived[8][0]["particle_keys"])
            results=[]
            for arm in ("dps8","dps16",*ARMS):
                if arm.startswith("dps"):
                    steps=int(arm[3:])
                    r,cost=archived[steps]
                    img,dt,gpu=r["windows"][...,-1],r["step_s"],cost["device"]
                else:
                    img,dt=replay((arm,kernels[arm]),b,cold,archived[8][0]["particle_keys"])
                    gpu,steps=device,8
                img=np.where(m[:,None],b["y"],img)
                extra=b["neutral_ms"] if arm=="response8" else np.zeros_like(dt)
                results.append(dict(case=i,arm=arm,gpu=gpu,warm=len(dt),nfe=steps,
                    backward=0 if arm.startswith("proj") else steps,extra_fm_nfe=2 if arm=="response8" else 0,
                    cold_s=float(cold["seconds"]),action_ms=b["action_ms"][1:].mean(),
                    acquisition_s=float(b["online_s"]),extra_ms=extra.mean(),first_ms=dt[0]*1e3,
                    steady_ms=dt[1:].mean()*1e3,p95_ms=np.quantile(dt[1:],.95)*1e3,
                    serial_s=float(b["online_s"])+extra.sum()/1000+dt.sum(),
                    **metrics(b["label"],img,m,b["z"])))
            atomic_json(p,dict(identity=identity,rows=results))
        result=read_json(p)
        if result["identity"]!=identity:raise ValueError("resume")
        rows.extend(result["rows"])
        print("DIFF",i+1,round(clock()-start,2),flush=True)
    if len(rows)!=576 or sum(r["warm"] for r in rows)!=6031*6:raise ValueError("count")
    table(out/"cases.csv",rows)
    atomic_json(out/"run.json",dict(wall_s=clock()-start,device=device))
    report_bundle(out,["cases.csv","model_run.json","run.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("DIFF_OK",len(rows),flush=True)


if __name__=="__main__":main(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
