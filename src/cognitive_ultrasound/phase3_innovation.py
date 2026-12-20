"""Same-state FM innovation and DPS factorial probe. No training or action changes."""
from .phase3_readout import (sources,case,contract,bundle,SingleReplay,project,metrics,
    raw,fetch,read_json,digest,atomic_json,clock,METRICS)
from .fusion_eval import SHA
from .coupled_solver import blend
from pathlib import Path
import sys
import numpy as np

PARENT="phase3-readout-2009130"
REV="100b09256d5979052b8ddb12f1e3be923d50adb2"
N=33
TARGETS=(3,10,17,24,31)
K=(4,8,16)


def parent_check(root,s):
    spec=read_json(root/"protocol.json")
    if (spec["revision"]!=REV or spec["ref"]!=digest(s[1]) or spec["steps"]!=[50,4,8,16]
        or read_json(root/"complete.json")["rows"]!=96*41):
        raise ValueError("wrong readout job")
    return digest(spec)


def initial(w,features,kind):
    prev,neutral,real=features
    if kind=="seq":
        return w
    if kind=="residual":
        changed=w.copy()
        changed[...,2]+=(real-neutral).repeat(2,axis=0)
        return changed
    tgt={"prev":prev,"neutral":neutral,"real":real}[kind]
    return blend(w,tgt,np.ones_like(tgt),np)


def query(engine,w,c,y,m,keys,t,use_current=True):
    # Restore the literal FIFO state before t. Only t=1 has missing history.
    if t==1:
        buf,h=c["resume_buffer"],c["resume_mask"]
    else:
        buf=np.concatenate([c["resume_buffer"][...,1:],y[1]],-1) if t==2 else y[t-3:t,...,0].transpose(1,2,0)
        hist=m[[t-2,t-1,t-1]].T
        h=np.broadcast_to(hist[None],buf.shape).astype(np.float32)
    obs=y[t] if use_current else np.zeros_like(y[t])
    mask=m[t] if use_current else np.zeros_like(m[t])
    u=engine.kernel(w,np.ascontiguousarray(buf),np.ascontiguousarray(h),keys[t-1],obs,mask.astype(np.float32))
    a=np.asarray(u[0])
    if not np.isfinite(a).all():
        raise ValueError("nonfinite update")
    return a


def score(images,x,m,times):
    q=metrics(images,x[times],m[times]).mean(0)
    return dict(zip(METRICS,q.tolist()))


def run_case(eng,x,a,m,y,base,z):
    rows=[]
    ts=np.asarray(TARGETS)
    w=base["windows"]
    keys=base["keys"]
    start=clock()
    # A single serial post-injection run. Its matched one-step controls use untouched seq history.
    post=[w[0]]
    for t in range(1,N):
        post.append(query(eng,initial(post[-1],z[t-1],"real"),a,y,m,keys,t))
    serial_s=clock()-start
    start=clock()
    for kind,windows in (("seq",w),("real",np.asarray(post))):
        for section,idx in (("targets",ts),("all",np.arange(1,N)),("tail",np.arange(25,N))):
            img=project(windows[idx,...,-1:],y[idx])
            rows.append(dict(mode="chain",init=kind,current_dps=1,section=section,**score(img,x,m,idx)))
    for kind in ("seq","prev","neutral","real","residual"):
        starts=[initial(w[t-1],z[t-1],kind) for t in ts]
        for dps in (1,0):
            # Masked-out current evidence never enters guidance. The same target projection
            # is still made after sampling. Unprojected errors are kept separately.
            result=np.stack([query(eng,u,a,y,m,keys,t,dps) for t,u in zip(ts,starts)])
            align=None
            if kind=="seq" and dps:
                align=float(abs(result-w[ts]).max())
                np.testing.assert_allclose(result,w[ts],atol=2e-4,rtol=2e-4)
            v=result[...,2:3]
            h=np.broadcast_to(m[ts,None,:,None],v.shape)
            before=np.stack(starts)[...,2:3]
            after=project(v,y[ts])
            rows.append(dict(mode="branch",init=kind,current_dps=dps,section="targets",
                alignment=align,raw_observed_mae=abs(v-x[ts])[h].mean(),
                init_observed_mae=abs(before-x[ts])[h].mean(),
                init_unknown_mae=abs(before-x[ts])[~h].mean(),**score(after,x,m,ts)))
    return rows,dict(post_wall_s=serial_s,branches_and_metrics_s=clock()-start)


def main(out,data,ckpt):
    s=sources(out,data,ckpt)
    parent=out.parent/PARENT
    parent_id=parent_check(parent,s)
    key=contract(out,s,stage="innovation",parent=parent_id,count=16,frames=N,steps=list(K),targets=list(TARGETS))
    engines={}
    rows,times=[],[]
    for i in range(16):
        x,a,m,y,ref,tag=case(s,data,i)
        path=out/"charts"/f"{i}.npz"
        z=fetch(path,digest([tag,SHA,N,"same-noise",(out/"revision.txt").read_text().strip()]))["low"]
        for k in K:
            dest=out/"cases"/f"{i}-{k}.json"
            identity=digest([key,tag,raw(z),k])
            if not dest.exists():
                b=fetch(parent/"windows"/str(k)/f"{i:03d}.npz",digest([parent_id,tag,k]))
                np.testing.assert_array_equal(b["keys"],ref["keys"])
                if k not in engines:
                    engines[k]=SingleReplay(ckpt,k)
                t=clock()
                test=query(engines[k],b["windows"][2],a,y,m,b["keys"],3)
                np.testing.assert_allclose(test,b["windows"][3],atol=2e-4,rtol=2e-4)
                warm=clock()-t
                r,dt=run_case(engines[k],x,a,m,y,b,z)
                dt.update(check_compile_s=warm,gpu=engines[k].jax.devices()[0].device_kind,
                          feature_s_shared=read_json(path.with_suffix(".json"))["feature_s"])
                atomic_json(dest,dict(key=identity,rows=r,timing=dt))
            rec=read_json(dest)
            if rec["key"]!=identity:
                raise ValueError("resume")
            rows.extend(dict(case=i,steps=k,**v) for v in rec["rows"])
            times.append(dict(case=i,steps=k,**rec["timing"]))
        print("INNOVATION",i+1,flush=True)
    bundle(out,"innovation",rows,times,["torch.json"])


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
