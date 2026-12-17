"""Portable 16/50 step paired evaluator for frozen external 14-line trajectories."""
import argparse,itertools,re,time
from pathlib import Path
import numpy as np
from .fusion_bench import shared_info,sha_mask
from .fusion_eval import (reference_result,read,fetch,artifact,commit_array,quality,
                          read_json,atomic_json,digest,sha256,table,report_bundle,bind)
from .student_casl import replay_engine
from .cross_casl import replay
from .hset_report import chosen

NATIVE={"real1":1977746,"dist1":1977747,"continue1":1977748}


def validate(m,x,a):
    if (m.dtype!=bool or m.shape!=(len(x),112) or not (m.sum(1)==14).all()
        or not np.array_equal(m[0],a["mask"])):
        raise ValueError("invalid complete mask sequence or wrong cold state")
    return m


def supplied(folder,n,src,info,x,a):
    p=artifact(folder,"masks",n)
    receipt=read_json(p.with_suffix(".json"))
    if any(not re.fullmatch("[0-9a-f]{"+str(k)+"}",receipt[f]) for f,k in
            [("git",40),("config",64),("weights",64)]):
        raise ValueError("missing source hashes")
    identity=[receipt[k] for k in ("git","config","weights")]
    if (receipt["shared"]!=digest(info) or receipt["case"]!=n or receipt["source"]!=src or
        receipt["seed"]!=int(a["seed"]) or receipt["sha256"]!=sha256(p)):
        raise ValueError("unverified candidate source")
    with np.load(p,allow_pickle=False) as f:
        m=validate(f["mask"],x,a)
    return m,digest(identity)


def paired(rows):
    out=[]
    for i in sorted({r["case"] for r in rows}):
        for k in sorted({r["steps"] for r in rows}):
            for u,v in itertools.combinations([r for r in rows if r["case"]==i and r["steps"]==k],2):
                out.append(dict(case=i,steps=k,arm=u["arm"],control=v["arm"],
                           **{j:u[j]-v[j] for j in ("psnr","ssim","mae","unobserved_mae")}))
    return out


def subset(count,indices_file=None,stress=False):
    if indices_file is None:
        return list(range(count))
    if stress:
        raise ValueError("stress population is frozen")
    indices=read_json(indices_file)
    if (not isinstance(indices,list) or len(indices)<2
        or any(type(i) is not int or not 0<=i<count for i in indices)
        or len(set(indices))!=len(indices)):
        raise ValueError("expected unique zero-based case indices in range")
    return indices


def run(out,data,checkpoint,count,steps,candidates,stress,indices_file=None):
    root,info=shared_info(out,data)
    if not 1<=count<=160 or not steps or not set(steps)<={16,50} or len(set(steps))!=len(steps):
        raise ValueError("unlocked comparison")
    if {f.relative_to(checkpoint).as_posix():sha256(f) for f in checkpoint.rglob("*") if f.is_file()}!=info["official"]:
        raise ValueError("CASL weights")
    external={}
    for entry in candidates:
        arm,folder=entry.split("=",1)
        if not re.fullmatch("[A-Za-z0-9_-]+",arm) or arm in (*external,*NATIVE,"f0","score"):
            raise ValueError("arm identifier")
        external[arm]=Path(folder).resolve()
    native={}
    if stress:
        for name,jid in NATIVE.items():
            d=out.parent/f"flow-student-belief-fusion-{name}-{jid}"
            if read_json(d/"model_run.json")["shared"]!=digest(info):
                raise ValueError("different study")
            native[name]=(d,chosen(d))
    arms=["f0","score",*native,*external]
    contract=dict(cohort=digest(info),revision=(out/"revision.txt").read_text().strip(),arms=arms,
                  count=count,steps=steps,order=digest(info["names"][:count]),warm_start=450,
                  native={k:v[1] for k,v in native.items()},external={k:str(v) for k,v in external.items()})
    indices=subset(count,indices_file,stress)
    if indices_file is not None:
        contract.update(indices=indices,indices_sha=sha256(indices_file),
                        chosen_order=digest([info["names"][i] for i in indices]))
    bind(out,contract)
    rows=[]
    origin={}
    start=time.perf_counter()
    engines={}
    loads={}
    for i in indices:
        n=info["names"][i]
        x,a,src=read(root,data,n,info)
        f0=reference_result(root,n,src,"f0")
        for arm in arms:
            source=None
            if arm in ("f0","score"):
                source=reference_result(root,n,src,arm)
                m=source["masks"]
                fingerprint=info[arm]
            elif arm in native:
                d,rec=native[arm]
                p=artifact(d,"actions_"+arm,n)
                m=fetch(p,digest([src,rec,arm]))["mask"]
                source=fetch(artifact(d,"replay_"+arm,n),digest([src,rec,arm,sha256(p)]))
                fingerprint=rec["weights"]
            else:
                m,fingerprint=supplied(external[arm],n,src,info,x,a)
            if origin.setdefault(arm,fingerprint)!=fingerprint:
                raise ValueError("candidate changed across cases")
            validate(m,x,a)
            for k in steps:
                r=source if k==50 else None
                wall=None
                kind="existing50"
                if k==16 and arm in ("f0","score") and i<64:
                    prev=out.parent/"flow-student-belief-fusion-expand2-1978013"
                    path=artifact(prev,arm+str(k),n)
                    r=fetch(path,digest(["expand",src,arm,k,sha_mask(m)]))
                    if r is not None:
                        kind="existing16"
                        wall=read_json(path.with_suffix(".json"))["wall"]
                if r is None:
                    path=artifact(out,arm+str(k),n)
                    key=digest([src,arm,k,sha_mask(m),fingerprint,contract])
                    r=fetch(path,key)
                    kind="resumed"
                    if r is None:
                        kind="fresh"
                        if k not in engines:
                            t=time.perf_counter()
                            engine=replay_engine(checkpoint,k)
                            engine.jax.config.update("jax_default_matmul_precision","highest")
                            engines[k]=engine
                            loads[str(k)]=dict(load_s=time.perf_counter()-t,device=engine.jax.devices()[0].device_kind)
                        t=time.perf_counter()
                        r=replay(engines[k],x,a,m)
                        wall=time.perf_counter()-t
                        loads[str(k)].setdefault("first_warm_incl_compile_s",float(r["step_s"][0]))
                        commit_array(path,r,source=key,wall=wall)
                    wall=read_json(path.with_suffix(".json"))["wall"]
                if not (np.array_equal(m,r["masks"]) and np.array_equal(f0["keys"],r["keys"])
                        and np.array_equal(a["prediction"],r["images"][0])):
                    raise ValueError("evidence changed")
                q=quality(x,r)
                dt=r["step_s"]
                rows.append(dict(case=i,arm=arm,steps=k,frames=len(x),kind=kind,mask_hash=sha_mask(m)[:16],
                    psnr=q[:,0].mean(),ssim=q[:,1].mean(),mae=q[:,2].mean(),unobserved_mae=q[:,3].mean(),
                    first_warm_s=dt[0],steady_ms=1000*dt[1:].mean(),sync_s=dt.sum(),wall_s=wall,cold_s=float(a["seconds"])))
        print("QUICK_EVAL",i,flush=True)
    table(out/"cases.csv",rows)
    table(out/"pairs.csv",paired(rows))
    atomic_json(out/"runtime.json",dict(loads=loads,wall=time.perf_counter()-start,identities=origin))
    report_bundle(out,["cases.csv","pairs.csv","model_run.json","revision.txt","runtime.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("SCREEN_OK",len(rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("out","data","checkpoint"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--count",type=int,default=64)
    parser.add_argument("--steps",type=int,nargs="+",default=[16])
    parser.add_argument("--candidate",action="append",default=[])
    parser.add_argument("--indices-file",type=Path)
    parser.add_argument("--stress",action="store_true")
    args=parser.parse_args()
    run(args.out,args.data,args.checkpoint,args.count,args.steps,args.candidate,args.stress,args.indices_file)
