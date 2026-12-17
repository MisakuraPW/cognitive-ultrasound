"""Whole validation videos, fixed policies, warm 16 versus 50. No model selection."""
import sys
import time
import hashlib
from pathlib import Path

import numpy as np

from .cross_casl import replay
from .fusion_bench import sha_mask
from .fusion_eval import (actions, artifact, atomic_json, cold_starts, commit_array,
                          digest, fetch, policies, quality, read, read_json, report_bundle,
                          setup, sha256, table)

AXES = ("time", "depth", "angle")
COLUMNS = ("psnr", "ssim", "mae", "unobserved_mae") + tuple(
    f"{axis}_{field}" for axis in AXES for field in ("mae", "out", "truth")
)


def differences(x, y):
    """One row per warm frame. Temporal difference uses the previous available frame."""
    if x.shape != y.shape or x.ndim != 4 or len(x) < 4:
        raise ValueError("unaligned or short")
    cols = []
    for axis in range(3):
        a, b = [np.diff(v if axis == 0 else v[1:], axis=axis) for v in (x, y)]
        cols.extend(np.abs(v).mean((1, 2, 3), dtype=np.float64) for v in (b-a, b, a))
    return np.column_stack(cols)


def sections(q):
    if q.shape != (len(q), len(COLUMNS)) or len(q)<3 or not np.isfinite(q).all():
        raise ValueError("incomplete scores")
    for name, block in zip(("all","early","middle","late"), (q,*np.array_split(q,3))):
        row = dict(zip(COLUMNS, block.mean(0)))
        for axis in AXES:
            v = row[axis+"_truth"]
            row[axis+"_ratio"] = row[axis+"_out"]/v if v else None
        yield dict(segment=name, warm_frames=len(block), **row)


def validate(x, a, mask, r):
    y = r["images"]
    if (mask.shape != (len(x),112) or mask.dtype != bool or not (mask.sum(1)==14).all()
        or not np.array_equal(mask, r["masks"]) or not np.array_equal(mask[0],a["mask"])
        or not np.array_equal(y[0],a["prediction"]) or y.shape!=x.shape
        or len(r["keys"])!=len(x)-1 or len(r["step_s"])!=len(x)-1
        or not np.isfinite(y).all() or not np.isfinite(r["step_s"]).all()):
        raise ValueError("replay mismatch")


def evaluate(out, data, checkpoint, info):
    from .student_casl import replay_engine
    start = time.perf_counter()
    if {p.relative_to(checkpoint).as_posix():sha256(p) for p in checkpoint.rglob("*")
            if p.is_file()} != info["official"]:
        raise ValueError("CASL weights")
    engines, rows, clocks = {}, [], []
    for i,n in enumerate(info["names"]):
        x,a,src=read(out,data,n,info,full=True)
        chain=None
        for arm in info["arms"]:
            act=artifact(out,"actions_"+arm,n)
            m=fetch(act,digest([src,{},arm]))["mask"]
            action=read_json(act.with_suffix(".json"))["stats"]
            for k in (50,16):
                dest=artifact(out,"metrics_"+arm+str(k),n)
                identity=digest([src,arm,k,sha256(act)])
                z=fetch(dest,identity)
                if z is None:
                    compile_here=k not in engines
                    init=time.perf_counter()
                    if compile_here:
                        engine=replay_engine(checkpoint,k)
                        engine.jax.config.update("jax_default_matmul_precision","highest")
                        engines[k]=engine
                    engine=engines[k]
                    load_s=time.perf_counter()-init if compile_here else 0.
                    tick=time.perf_counter()
                    r=replay(engine,x,a,m)
                    wall=time.perf_counter()-tick
                    validate(x,a,m,r)
                    q=np.column_stack((quality(x,r),differences(x,r["images"])))
                    z=dict(metrics=q,timing=r["step_s"],keys=r["keys"])
                    list(sections(q))
                    commit_array(dest,z,source=identity,wall_s=wall,load_s=load_s,
                                 gpu=engine.jax.devices()[0].device_kind,first_use=compile_here)
                receipt=read_json(dest.with_suffix(".json"))
                if chain is None:
                    chain=z["keys"]
                dt=z["timing"]
                if (not np.array_equal(chain,z["keys"]) or len(dt)!=len(x)-1
                    or len(z["metrics"])!=len(dt) or not np.isfinite(dt).all()):
                    raise ValueError("different RNG or length")
                ids=dict(case=i,arm=arm,steps=k,frames=len(x),mask_hash=sha_mask(m),
                         keys_sha=hashlib.sha256(chain.tobytes()).hexdigest())
                clocks.append(dict(**ids,**{v:receipt[v] for v in ("wall_s","load_s","gpu","first_use")},
                                   cold_s=float(a["seconds"]),stream_s=action["stream_s"],
                                   action_ms=action["action_ms"],first_warm_s=dt[0],sync_s=dt.sum(),
                                   steady_ms=1000*dt[1:].mean(),p95_ms=1000*np.quantile(dt[1:],.95)))
                rows.extend(dict(**ids,**v) for v in sections(z["metrics"]))
        print("LONG_CASE",i+1,len(x),time.perf_counter()-start,flush=True)
    if len(rows)!=1024 or len({v["gpu"] for v in clocks})!=1:
        raise ValueError("not a matched panel")
    table(out/"cases.csv",rows)
    table(out/"timing.csv",clocks)
    atomic_json(out/"backend.json",dict(run=digest(info),order=info["order"],steps=[50,16],
                score=info["score"],f0=info["f0"],cap=None,window=450,wall_this_replay_session_s=time.perf_counter()-start))
    report_bundle(out,["cases.csv","timing.csv","revision.txt","torch.json","backend.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("LONG_OK",len(rows),flush=True)


if __name__=="__main__":
    out,data,cp=map(Path,sys.argv[1:4])
    phase=sys.argv[4]
    if phase=="cold":
        cold_starts(out,data,cp,long=True)
    else:
        base,info=setup(out,data,long=True)
        if phase=="actions":
            model,p,heads=policies(out,base,info)
            actions(out,data,out,info,model,p,{k:heads[k] for k in info["arms"]},{},64,full=True)
        elif phase=="replay":
            evaluate(out,data,cp,info)
        else:
            raise ValueError(phase)
