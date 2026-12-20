"""Overlapping three-slot windows, parallel chunks with one boundary exchange."""
import sys
from pathlib import Path
import numpy as np
from .phase3_readout import (SingleReplay, sources, case, contract, bundle, clock,
    atomic_json, read_json, digest, raw, metrics, METRICS, project, fetch, commit_array)

L=8
B=4
T=L*B
ARMS=("serial4","serial8","independent4","independent8","linked4x2")


def seeds(m,y,cold):
    # Each internal boundary starts with the last three sparse measurements only.
    h=[cold["resume_posterior_samples"][0]]
    for j in range(L,T,L):
        slots=[]
        for t in range(j-2,j+1):
            idx=np.flatnonzero(m[t])
            slots.append(np.stack([np.interp(np.arange(112),idx,row[idx]) for row in y[t,...,0]]))
        h.append(np.stack(slots,-1))
    return np.stack(h).astype(np.float32)


def inputs(m,y,cold,keys):
    prev=[]
    buf,h=cold["resume_buffer"],cold["resume_mask"]
    for t in range(1,T+1):
        prev.append((buf,h))
        buf=np.concatenate((buf[...,1:],y[t]),axis=-1)
        now=np.broadcast_to(m[t,None,:,None],y[t].shape).astype(h.dtype)
        h=np.concatenate([h[...,1:2],now,now],axis=-1)
    return (np.stack([v[0] for v in prev]),np.stack([v[1] for v in prev]),
            keys[:T],y[1:T+1],m[1:T+1].astype("f"))


def exchange(first,init,xp):
    # End window t=(j+1)*8, not an action or a readout from the next chunk.
    return xp.concatenate((init[:1],first[:-1,-1]),axis=0)


def build(eng,width):
    jax=eng.jax
    def one(initial,*data):
        def step(h,obs):
            w,*_=eng.kernel(h,*obs)
            return w,w
        return jax.lax.scan(step,initial,data)[1]
    # Keep serial inference unbatched, even at width one.
    def apply(h,*arrays):
        if width==1:
            return one(h[0],*arrays)[None]
        return jax.vmap(one)(h,*(a.reshape((width,T//width)+a.shape[1:]) for a in arrays))
    return jax.jit(apply)


def execute(arm,kernels,m,y,cold,keys):
    # Include the buffer/seed preparation, transfers, both sweeps and output synchronization.
    t0=clock()
    batched=not arm.startswith("serial")
    init=seeds(m,y,cold) if batched else cold["resume_posterior_samples"][:1]
    pack=inputs(m,y,cold,keys)
    t1=clock()
    k=8 if arm.endswith("8") else 4
    fn=kernels[k,B if batched else 1]
    stage=fn(init,*pack)
    if arm=="linked4x2":
        import jax.numpy as jnp
        reset=exchange(stage,init,jnp)
        stage=fn(reset,*pack)
    w=np.asarray(stage).reshape(T,112,112,3)
    img=project(w[...,2:3],y[1:T+1])
    t2=clock()
    if w.dtype!=np.float32 or not np.isfinite(w).all():
        raise ValueError("invalid block posterior")
    return img,dict(pack_s=t1-t0,sync_s=t2-t1,total_s=t2-t0,
                    calls_per_frame=k*(2 if arm=="linked4x2" else 1))


def report(img,x,m):
    err=img-x[1:T+1]
    dm=np.abs(np.diff(err,axis=0)).mean((1,2,3))
    q=metrics(img,x[1:T+1],m[1:T+1])
    index=np.arange(T)
    seam=(index>=L)&(index%L<2)
    result=[]
    for label,sel in (("all",index>=0),("head",index<L),("seam",seam),
                      ("inside",(index>=L)&~seam),("tail",index>=T-L)):
        result.append(dict(section=label,frames=int(sel.sum()),
             temporal_mae=dm[sel[1:]].mean(),**dict(zip(METRICS,q[sel].mean(0)))))
    return result


def main(out,data,ckpt):
    s=sources(out,data,ckpt)
    identity=contract(out,s,stage="blocks",count=16,frames=T+1,arms=list(ARMS),
                      chunks=B,length=L,exchange=1,offline_max_wait_frames=T-1)
    engines={k:SingleReplay(ckpt,k) for k in (4,8)}
    kernels={(k,b):build(e,b) for k,e in engines.items() for b in (1,B)}
    gpu=engines[4].jax.devices()[0].device_kind
    timings,rows=[],[]
    for i in range(16):
        x,a,m,y,ref,tag=case(s,data,i)
        if len(x)<T+1:
            raise ValueError("insufficient real frames")
        args=(kernels,m,y,a,ref["keys"])
        if i==0:
            prep={}
            for arm in ARMS:
                img,dt=execute(arm,*args)
                prep[arm]=dt
                if arm.startswith("serial"):
                    v=engines[int(arm[-1])].run(a,m[:T+1],y[:T+1])
                    np.testing.assert_array_equal(v["keys"],ref["keys"][:T])
                    dt["serial_max_abs"]=float(abs(v["images"][1:]-img).max())
                    dt["serial_close"]=bool(np.allclose(v["images"][1:],img,atol=2e-4,rtol=2e-4))
            atomic_json(out/"preheat.json",prep)
            print("BLOCK_PREHEAT",prep,flush=True)
        for j in range(len(ARMS)):
            arm=ARMS[(i+j)%len(ARMS)]
            file=out/"cases"/f"{i}-{arm}.json"
            key=digest([identity,arm,tag,gpu])
            if not file.exists():
                img,dt=execute(arm,*args)
                atomic_json(file,dict(key=key,rows=report(img,x,m),dt=dt))
            obj=read_json(file)
            if obj["key"]!=key:
                raise ValueError("resume")
            timings.append(dict(case=i,arm=arm,gpu=gpu,index=j,**obj["dt"]))
            rows.extend(dict(case=i,arm=arm,source=tag,**r) for r in obj["rows"])
        print("BLOCKS",i+1,flush=True)
    bundle(out,"blocks",rows,timings,["preheat.json"])


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
