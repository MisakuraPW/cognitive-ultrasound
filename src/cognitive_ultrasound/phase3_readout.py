"""Phase III: immutable score replay, one physical posterior particle, causal windows."""
import hashlib
import sys
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from .recon_single import SingleReplay
from .fusion_bench import shared_info
from .fusion_eval import read, reference_result, measurements, commit_array, artifact, fetch
from .preparation.common import digest, read_json, atomic_json
from .provenance import sha256
from .student_protocol import report_bundle
from .predict_report import table
from .config import ROOT

STEPS = (50, 4, 8, 16)
LABELS = ("now","late1","late2","mean1","mean2")
METRICS = ("psnr","ssim","mae","unobserved_mae","mse")


def raw(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sources(out,data,ckpt=None):
    shared,info=shared_info(out,data)
    sys.path.insert(0,str(ROOT/"scripts/quickshow"))
    from make_reference import reconstruct
    from benchmark import STUDY, baseline
    if digest(info)!=STUDY:
        raise ValueError("incorrect archive")
    if ckpt is not None and {p.relative_to(ckpt).as_posix():sha256(p) for p in ckpt.rglob("*") if p.is_file()}!=info["official"]:
        raise ValueError("official CASL mismatch")
    reconstruct(out.parent,out/"locked")
    meta,lens,masks,_,target=baseline(out/"locked")
    if int(lens[:96].sum())-96!=6031 or meta["study"]!=STUDY:
        raise ValueError("invalid replay96")
    return shared,info,masks,target


def case(s,data,i):
    root,info,masks,quality=s
    name=info["names"][i]
    x,a,src=read(root,data,name,info)
    ref=reference_result(root,name,src,"score")
    m=masks[i,:len(x)]
    np.testing.assert_array_equal(ref["masks"],m)
    np.testing.assert_array_equal(a["prediction"],ref["images"][0])
    obs=np.where(m[:,None,:,None],x,np.float32(0))
    return x,a,m,obs,ref,digest([src,raw(m),raw(obs),raw(ref["keys"])])


def metrics(pred,x,m):
    return np.asarray([[q[k] for k in METRICS] for p,y,h in zip(pred,x,m,strict=True)
                       for q in [measurements(y,p,np.broadcast_to(h[None,:,None],p.shape))]])


def project(w,obs):
    return np.where(obs!=0,obs,w)


def slots(w,obs):
    # Position time t is available in windows t, t+1 and t+2.
    return [project(w[d:,...,2-d:3-d],obs[:len(w)-d]) for d in range(3)]


def summarize_windows(w,obs,x,m):
    v=slots(w,obs)
    result=[]
    for j,label in enumerate(LABELS):
        d=(0,1,2,1,2)[j]
        n=len(w)-d
        stack=np.stack([p[:n] for p in v[:d+1]],0).astype(float)
        pred=v[d] if j<3 else stack.mean(0).astype(np.float32)
        q=metrics(pred[1:],x[1:n],m[1:n])
        # Temporal differences use only scored targets (no synthetic predecessor).
        diff=np.abs(np.diff(pred[1:]-x[1:n],axis=0)).mean((1,2,3))
        parts=((stack-x[:n])**2).mean((0,2,3,4))[1:]
        diversity=stack.var(0).mean((1,2,3))[1:]
        if j>=3:
            np.testing.assert_allclose(parts-diversity,q[:,4],atol=1e-7)
        for scope,count in (("available",n-1),("common",len(w)-3)):
            row=dict(mode=label,wait=d,scope=scope,targets=count,
                     temporal_mae=float(diff[:count-1].mean()))
            row.update(zip(METRICS,q[:count].mean(0).tolist()))
            if j>=3:
                row.update(component_mse=parts[:count].mean(),disagreement=diversity[:count].mean())
            result.append(row)
    return result


def bundle(out,stage,rows,timing,extra=()):
    table(out/"cases.csv",rows)
    table(out/"timing.csv",timing)
    report_bundle(out,["revision.txt","protocol.json","cases.csv","timing.csv",*extra])
    atomic_json(out/"complete.json",dict(rows=len(rows),stage=stage,**read_json(out/"analysis_receipt.json")))
    print("PHASE3_OK",stage,len(rows),flush=True)


def contract(out,s,**kw):
    p=dict(ref=digest(s[1]),revision=(out/"revision.txt").read_text().strip(),
           cold=500,interval=450,noise_index=449,precision="fp32",lines=14,
           fm_particles=4,read_particle=0,**kw)
    path=out/"protocol.json"
    if path.exists() and read_json(path)!=p:
        raise ValueError("incompatible resume")
    atomic_json(path,p)
    return digest(p)


def main(out,data,ckpt):
    start=clock()
    s=sources(out,data,ckpt)
    key=contract(out,s,stage="readout",count=96,steps=list(STEPS),warm=6031)
    engines={}
    rows,times=[],[]
    for i in range(96):
        x,a,m,y,ref,tag=case(s,data,i)
        for k in STEPS:
            dest=out/"windows"/str(k)/f"{i:03d}.npz"
            ident=digest([key,tag,k])
            r=fetch(dest,ident)
            if r is None:
                init=clock()
                first=k not in engines
                if first:
                    engines[k]=SingleReplay(ckpt,k)
                eng=engines[k]
                t=clock()
                r=eng.run(a,m,y)
                wall=clock()-t
                np.testing.assert_array_equal(ref["keys"],r["keys"])
                r.pop("images")
                commit_array(dest,r,source=ident,wall=wall,setup=t-init,first=first,
                             device=eng.jax.devices()[0].device_kind)
            np.testing.assert_array_equal(ref["keys"],r["keys"])
            cost=read_json(dest.with_suffix(".json"))
            info=dict(case=i,steps=k,frames=len(x),source=tag)
            dt=r["step_s"]
            tim=dict(**info,gpu=cost["device"],load_s=cost["setup"],wall_s=cost["wall"],
                     first_call=cost["first"],first_ms=dt[0]*1000,steady_ms=dt[1:].mean()*1000,
                     p95_ms=np.percentile(dt[1:],95)*1000,cold_archive_s=float(a["seconds"]))
            start_q=clock()
            for row in summarize_windows(r["windows"],y,x,m):
                rows.append(dict(**info,**row))
            if k==50:
                img=project(r["windows"][...,2:3],y)
                d=abs(img[1:]-ref["images"][1:])
                old=metrics(ref["images"][1:],x[1:],m[1:]).mean(0)
                np.testing.assert_allclose(old[[0,1,3]],s[3][i],atol=1e-7,rtol=0)
                tim.update(first_error=d[0].max(),max_error=d.max(),mean_error=d.mean(),
                           within=bool(np.allclose(img,ref["images"],atol=2e-4,rtol=2e-4)),
                           archived_ms=ref["step_s"][1:].mean()*1000)
                rows.append(dict(**info,mode="archive",wait=0,scope="available",targets=len(x)-1,
                                 **dict(zip(METRICS,old.tolist()))))
            tim["metrics_s"]=clock()-start_q
            times.append(tim)
            if i<2:
                print("CHECK",i,k,tim["steady_ms"],tim.get("max_error"),flush=True)
        print("READOUT",i+1,96,round(clock()-start,1),flush=True)
    if sum(t["frames"]-1 for t in times if t["steps"]==50)!=6031:
        raise ValueError("missing cases")
    bundle(out,"readout",rows,times)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
