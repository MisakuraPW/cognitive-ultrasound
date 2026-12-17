"""Short-step ranking calibration on immutable trajectories. Read archived 50 only."""
import sys,time
from pathlib import Path
import numpy as np
from . import hset_report as hs
from .fusion_eval import SCORE,SHA,REF,quality,reference_result,read,artifact,fetch,commit_array
from .preparation.common import digest,read_json,atomic_json
from .provenance import sha256
from .student_protocol import report_bundle
from .cross_casl import replay
from .speedbench import fingerprint
from .predict_report import table

SHARED="flow-student-belief-fusion-ref-1977700"
REV="39842d456d1bed38ae3f80a59b53558875ad03b8"
STRUCTURED="flow-student-belief-hset-structured-1977236"
FIXED="flow-student-belief-hset-fixed-1977379"


def shared_info(out,data):
    from .fusion_eval import population,plan,locked,WEIGHT,fingerprint
    root=out.parent/SHARED
    _,_,c,_=locked(out,data)
    info=read_json(root/"model_run.json")
    if (info["revision"]!=REV or info["score"]!=SHA or info["f0"]!=WEIGHT or
        info["names"]!=population(plan()[1])[1] or c["official"]!=info["official"] or
        any(fingerprint(data/"val"/n)!=info["files"][n] for n in info["names"])):
        raise ValueError("Shared run mismatch")
    return root,info


def pilot_sources(out,data):
    _,_,_,_,info,_=hs.contract(out,data,"score")
    score,structured,fixed=[out.parent/f for f in (SCORE,STRUCTURED,FIXED)]
    if (hs.chosen(score)["weights"]!=SHA or hs.chosen(structured)["weights"]!=
        "a2709bdb26ebe19cc23a45a2b81e148fdfdc7dd9cdede05e5050e3c30ae74bf3"):
        raise ValueError("pilot weights")
    for i,n in enumerate(info["names"]):
        if fingerprint(data/"val"/n)!=info["files"][n]:
            raise ValueError("changed case")
        x,a,src=read(out.parent/hs.PREVIOUS,data,n,info)
        r={"f0":hs.baseline(out,n,src)}
        for arm,d in (("score",score),("structured",structured)):
            fp=artifact(d,"fm",n)
            rec=hs.chosen(d)
            actions=fetch(fp,digest([src,rec]))["actions"]
            r[arm]=fetch(artifact(d,"backend",n),digest([src,rec,sha256(fp)]))
            if not np.array_equal(r[arm]["masks"],actions):
                raise ValueError("pilot actions")
        rec=read_json(fixed/"model_run.json")
        fp=artifact(fixed,"fm",n)
        fm=fetch(fp,digest([src,rec,dict(template=0.,empirical=1.,shrink=.5)]))
        for arm in ("template","empirical"):
            r[arm]=fetch(artifact(fixed,arm,n),digest([src,rec,sha256(fp),arm]))
            if not np.array_equal(r[arm]["masks"],fm[arm]):
                raise ValueError(arm)
        yield i,n,x,a,src,r


def expanded(out,data):
    root,info=shared_info(out,data)
    for i,n in enumerate(info["names"][:64]):
        x,a,src=read(root,data,n,info)
        yield i,n,x,a,src,{arm:reference_result(root,n,src,arm) for arm in REF}


def decide(rows):
    # Fixed calibration criterion. No step selection on the 64-case check.
    def scores(s):
        names=sorted({r["arm"] for r in rows}-{"f0"})
        values={k:np.array([r["psnr"] for r in rows if r["arm"]==k and r["steps"]==s])
                for k in names+["f0"]}
        return np.stack([values[k]-values["f0"] for k in names])
    target=scores(50)
    result={}
    for s in (4,16):
        diff=scores(s)
        mae=float(abs(diff.mean(1)-target.mean(1)).mean())
        agreement=float((np.sign(diff)==np.sign(target)).mean())
        result[str(s)]=dict(gap_mae=mae,agreement=agreement,
          pass_screen=mae<=.05 and agreement>=.7 and
          bool(np.array_equal(np.sign(diff.mean(1)),np.sign(target.mean(1)))))
    result["choice"]=next((s for s in (4,16) if result[str(s)]["pass_screen"]),50)
    return result


def run(out,data,checkpoint,phase):
    from .student_casl import replay_engine
    if phase=="pilot":
        info=hs.contract(out,data,"score")[4]
        cases=pilot_sources
    elif phase=="expand":
        info=shared_info(out,data)[1]
        cases=expanded
    else:
        raise ValueError(phase)
    if {f.relative_to(checkpoint).as_posix():sha256(f) for f in checkpoint.rglob("*") if f.is_file()}!=info["official"]:
        raise ValueError("official mismatch")
    engines={}
    stats={}
    rows=[]
    start=time.perf_counter()
    for i,n,x,a,src,records in cases(out,data):
        for arm,orig in records.items():
            masks=orig["masks"]
            if (not np.array_equal(orig["keys"],records["f0"]["keys"]) or
                not np.array_equal(orig["images"][0],a["prediction"]) or
                not (masks.sum(1)==14).all() or len(masks)!=len(x)):
                raise ValueError("archive alignment")
            for steps in (50,4,16):
                r=orig
                wall=None
                if steps!=50:
                    path=artifact(out,arm+str(steps),n)
                    key=digest([phase,src,arm,steps,sha_mask(masks)])
                    r=fetch(path,key)
                    if r is None:
                        if steps not in engines:
                            then=time.perf_counter()
                            e=replay_engine(checkpoint,steps)
                            e.jax.config.update("jax_default_matmul_precision","highest")
                            engines[steps]=e
                            stats[str(steps)]=dict(load_s=time.perf_counter()-then,gpu=e.jax.devices()[0].device_kind,jax=e.jax.__version__)
                        then=time.perf_counter()
                        r=replay(engines[steps],x,a,masks)
                        wall=time.perf_counter()-then
                        if not np.array_equal(r["keys"],orig["keys"]):
                            raise ValueError("different external seeds")
                        commit_array(path,r,source=key,wall=wall)
                    wall=read_json(path.with_suffix(".json"))["wall"]
                    if not np.array_equal(r["keys"],orig["keys"]) or not np.array_equal(masks,r["masks"]):
                        raise ValueError("trajectory changed")
                q=quality(x,r)
                dt=r["step_s"]
                rows.append(dict(case=i,arm=arm,steps=steps,frames=len(x),psnr=q[:,0].mean(),ssim=q[:,1].mean(),
                     unobserved_mae=q[:,3].mean(),cold_s=float(a["seconds"]),first_warm_s=dt[0],
                     steady_ms=1000*dt[1:].mean(),p95_ms=1000*np.quantile(dt[1:],.95),
                     sync_s=dt.sum(),wall_s=wall,mask_hash=sha_mask(masks)[:16]))
        print("QUICK_CASE",phase,i+1,time.perf_counter()-start,flush=True)
    if len(rows)!=(480 if phase=="pilot" else 768):
        raise ValueError("short evaluation")
    table(out/"cases.csv",rows)
    atomic_json(out/"benchmark.json",dict(phase=phase,elapsed_s=time.perf_counter()-start,
                engines=stats,screen=decide(rows),official=info["official"],version=info["revision"]))
    report_bundle(out,["cases.csv","revision.txt","benchmark.json"])
    atomic_json(out/"complete.json",dict(rows=len(rows),**read_json(out/"analysis_receipt.json")))
    print("QUICK_OK",phase,len(rows),decide(rows))


def sha_mask(m):
    import hashlib
    return hashlib.sha256(np.packbits(m).tobytes()).hexdigest()


if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
