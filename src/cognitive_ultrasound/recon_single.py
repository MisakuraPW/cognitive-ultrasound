"""Frozen CASL, physical particle zero only. No acquisition or cold sampling.

SingleReplay(checkpoint, steps=16).run(cold, masks, observed) returns
windows[T,112,112,3] (unprojected t-2,t-1,t), valid[T,3], images[T,H,W,1]
(official nonzero projection), keys[T-1,2] (outer pre-update seed),
particle_keys[T-1,2], final_seed, step_s. All values in dB/30+1.
Explicit masks govern DPS even at normalized zero. No reads from future frames.
"""
import inspect
from time import perf_counter
import numpy as np


def validate(cold, masks, observed):
    n=len(masks)
    if (not n or masks.shape!=(n,112) or masks.dtype!=bool or
        not np.all(masks.sum(1)==14) or observed.shape!=(n,112,112,1)
        or observed.dtype!=np.float32 or not np.isfinite(observed).all()
        or np.any(observed[...,0]*~masks[:,None,:])
        or not np.array_equal(cold["mask"],masks[0])
        or not np.array_equal(cold["measurement"],observed[0])
        or cold["resume_posterior_samples"].shape!=(2,112,112,3)
        or not np.array_equal(cold["resume_buffer"][...,-1:],observed[0])
        or not np.array_equal(cold["valid"],[False,False,True])):
        raise ValueError("incompatible cold state or measurement trajectory")


def advance(sample,split,history,buffer,mask,key,y,chosen,xp):
    outer,_,after=split(key,3)
    first=split(outer,2)[0]
    buffer=xp.concatenate([buffer[...,1:],y],axis=-1)
    mask=xp.concatenate([mask[...,:2],xp.broadcast_to(chosen[None,:,None],y.shape)],axis=-1)
    window=sample(buffer,mask,history,first)
    return window,buffer,xp.concatenate([mask[...,1:],mask[...,-1:]],axis=-1),after,first


class SingleReplay:
    def __init__(self,checkpoint,steps=16):
        from .student_casl import replay_engine
        engine=replay_engine(checkpoint,steps)
        self.reference=engine
        jax=self.jax=engine.jax
        jax.config.update("jax_default_matmul_precision","highest")
        from zea.func import split_seed
        posterior=inspect.unwrap(engine.adapter.agent.recover).keywords["posterior_sample"]
        diffusion=inspect.getclosurevars(posterior).nonlocals["model"]
        def one(buffer,mask,history,k):
            return diffusion.posterior_sample(measurements=buffer[None],mask=mask[None],
                initial_samples=history[None,None],seed=k,n_steps=500,initial_step=450,
                omega=10,track_progress_type=None)[0,0]
        self.kernel=jax.jit(lambda *a:advance(one,split_seed,*a,jax.numpy))

    def run(self,cold,masks,observed):
        validate(cold,masks,observed)
        windows=[cold["resume_posterior_samples"][0]]
        state=tuple(map(self.jax.numpy.asarray,(windows[0],cold["resume_buffer"],
                                               cold["resume_mask"],cold["resume_seed"])))
        keys=[np.asarray(state[3])]
        particles=[]
        times=[]
        for y,m in zip(observed[1:],masks[1:],strict=True):
            start=perf_counter()
            *state,k=self.kernel(*state,y,m.astype(np.float32))
            windows.append(np.asarray(state[0]))
            times.append(perf_counter()-start)
            keys.append(np.asarray(state[3]))
            particles.append(np.asarray(k))
        w=np.stack(windows)
        if w.dtype!=np.float32 or not np.isfinite(w).all():
            raise FloatingPointError("invalid posterior")
        images=np.where(observed!=0,observed,w[...,-1:])
        if not np.array_equal(images[0],cold["prediction"]):
            raise ValueError("cold projection mismatch")
        return dict(windows=w,valid=np.arange(len(w))[:,None]>=np.array([2,1,0]),
                    images=images,keys=np.stack(keys)[:-1],final_seed=keys[-1],
                    particle_keys=np.asarray(particles,dtype=keys[0].dtype).reshape(-1,2),
                    step_s=np.asarray(times))


def compare(engine,cold,masks,obs):
    from zea.func import split_seed
    r=engine.run(cold,masks,obs)
    ref=engine.reference
    ref.adapter.restore(cold)
    rows=[]
    for i in range(1,len(masks)):
        key=ref.adapter.state.seed
        np.testing.assert_array_equal(key,r["keys"][i-1])
        np.testing.assert_array_equal(split_seed(split_seed(key,3)[0],2)[0],r["particle_keys"][i-1])
        img,*_=ref.step(obs[i],masks[i],force=True)
        w=np.asarray(ref.adapter.state.posterior_samples)[0]
        err=abs(w-r["windows"][i])
        rows.append(dict(frame=i,max_abs=float(err.max()),mean_abs=float(err.mean()),
                         projected_max=float(abs(img-r["images"][i]).max()),
                         passed=bool(np.allclose(w,r["windows"][i],atol=2e-4,rtol=2e-4))))
    np.testing.assert_array_equal(ref.adapter.state.seed,r["final_seed"])
    return rows


def pilot(out,data,checkpoint):
    from .fusion_bench import shared_info
    from .fusion_eval import read,reference_result,sha256,atomic_json
    shared,info=shared_info(out,data)
    if {f.relative_to(checkpoint).as_posix():sha256(f) for f in checkpoint.rglob("*") if f.is_file()}!=info["official"]:
        raise ValueError("CASL weights")
    stats={}
    for steps in (16,50):
        engine=SingleReplay(checkpoint,steps)
        for i,arm in enumerate(("f0","score")):
            n=info["names"][i]
            x,cold,src=read(shared,data,n,info)
            masks=reference_result(shared,n,src,arm)["masks"][:(64 if steps==16 else 9)]
            obs=np.where(masks[:,None,:,None],x[:len(masks)],np.float32(0))
            rows=compare(engine,cold,masks,obs)
            stats[f"{arm}_{steps}"]=rows
            print("FIRST_PARTICLE",steps,arm,len(rows),max(t["max_abs"] for t in rows),flush=True)
            atomic_json(out/"alignment.json",stats)
    print("SINGLE_OK",all(t["passed"] for rr in stats.values() for t in rr))


if __name__=="__main__":
    from pathlib import Path
    import sys
    pilot(*map(Path,sys.argv[1:]))
