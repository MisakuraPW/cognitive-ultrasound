"""One fixed H4 / H1-H2 candidate per job. Freeze before opening B evaluation frames."""
from pathlib import Path
import sys
import numpy as np
from .belief_lock import locked, bind, WEIGHT, TEACHER
from .belief_equation import FIT, OLD, kernels
from .calibrate_report import PREVIOUS, REV, compare
from .cross_lock import artifact, fetch, commit_array, read, plan
from .memory_extra import ARCHIVE, INFO, unpack
from .preparation.common import atomic_json, digest, read_json
from .provenance import sha256
from .student_protocol import report_bundle
from .predict_report import table, interval

EPOCHS, BATCH = 5,16
TRAIN, DEV = 10,32
NAMES = ("update","score","particles","structured","joint")


def contract(out,data,arm):
    if arm not in (*NAMES,'fixed'):
        raise ValueError(arm)
    teacher,base,c,v = locked(out,data)
    old = out.parent/PREVIOUS
    if sha256(old/"analysis.tar.gz")!=ARCHIVE or sha256(old/"model_run.json")!=INFO:
        raise ValueError("unverified B source")
    info = read_json(old/"model_run.json")
    ident,full,names = plan()
    tr,dev,held = c["groups"]["train"],v["cases"][:32],info["names"]
    if (len(tr)!=1024 or len(dev)!=32 or len(held)!=32 or len(set(tr+dev+held))!=1088
        or set(tr+dev+held)&set(c["groups"]["test"]) or info["revision"]!=REV
        or info["f0"]!=WEIGHT or info["official"]!=c["official"] or info["seed"]!=c["seed"]
        or ident!=c["cohort"] or dev!=full[104:136] or held!=names[-32:]):
        raise ValueError("cohort identity")
    fp = out.parent/OLD/"fit.npz"
    if sha256(fp)!=FIT:
        raise ValueError("wrong analytical fit")
    with np.load(fp) as d:
        w=kernels(d["g"],d["v"])["k9"]
    record=dict(revision=(out/"revision.txt").read_text().strip(),arm=arm,epochs=EPOCHS,batch=BATCH,
                train=digest(tr),dev=digest(dev),held=digest(held),train_cap=TRAIN,dev_cap=DEV,cap=64,
                B=INFO,archive=ARCHIVE,kernel=w.tolist(),teacher=TEACHER,f0=WEIGHT,seed=4071,
                select="mean dev analytical recursive MSE",particles=4,nfe=2,lines=14)
    if arm=="fixed":
        record.update(epochs=0,batch=0,train_cap=0,dev_cap=0,select="none",coefficients=[0.,1.,.5])
    bind(out,record)
    return teacher,base,c,v,info,record


def baseline(out,n,src):
    old=out.parent/PREVIOUS
    fm=artifact(old,"fm",n)
    z=fetch(fm,src)
    ref=fetch(artifact(old,"m112_d112",n),digest([src,sha256(fm),"m112_d112"]))
    if not np.array_equal(unpack(z,"m112_d112"),ref["masks"]):
        raise ValueError("baseline action mismatch")
    return ref


def chosen(out):
    rec=read_json(out/"selected.json")
    if rec["weights"]!=sha256(out/"selected.pt") or rec["run"]!=digest(read_json(out/"model_run.json")):
        raise ValueError("wrong selection")
    return rec


def report(out,data,arm,checkpoint):
    from .hybrid_casl import Official
    from .cross_casl import replay
    _,_,_,_,info,record=contract(out,data,arm)
    rec=chosen(out)
    if {f.relative_to(checkpoint).as_posix():sha256(f) for f in checkpoint.rglob("*") if f.is_file()}!=info["official"]:
        raise ValueError("checkpoint")
    engine=Official(checkpoint)
    gpu=engine.jax.devices()[0].device_kind
    rows=[]
    for i,n in enumerate(info["names"]):
        old=out.parent/PREVIOUS
        x,cold,src=read(old,data,n,info)
        stamp=read_json(old/("back_pilot.json" if i<2 else "back_rest.json"))
        if stamp["device"]!=gpu or stamp["jax"]!=engine.jax.__version__ or stamp["fp32"]!="highest":
            raise ValueError("unpaired backend")
        ref=baseline(out,n,src)
        fp=artifact(out,"fm",n)
        fm=fetch(fp,digest([src,rec]))
        if not np.array_equal(fm["reference"],ref["masks"]):
            raise ValueError("reference drift")
        key=digest([src,rec,sha256(fp)])
        dest=artifact(out,"backend",n)
        cand=fetch(dest,key)
        if cand is None:
            cand=replay(engine,x,cold,fm["actions"])
            if not np.array_equal(cand["keys"],ref["keys"]):
                raise ValueError("unpaired RNG")
            commit_array(dest,cand,source=key)
        if not np.array_equal(cand["masks"],fm["actions"]) or not np.array_equal(cand["images"][0],ref["images"][0]):
            raise ValueError("replay mismatch")
        row=dict(case=i,frames=len(x),**read_json(fp.with_suffix(".json"))["stats"])
        for result in compare(x,dict(reference=ref,auto=cand)):
            tag="ref_" if result["arm"]=="casl/reference" else ""
            row.update({tag+k:v for k,v in result.items() if k not in ("arm","seed") and not (tag and k.startswith("d_"))})
        row.update(backend_s=float(cand["step_s"].sum()),ref_backend_s=float(ref["step_s"].sum()))
        rows.append(row)
        print("H_BACKEND",i+1,arm,row["psnr"],flush=True)
    if len(rows)!=32 or not all(r["actual_lines"]==14 for r in rows):
        raise ValueError("invalid evaluation")
    table(out/"cases.csv",rows)
    stats={k:interval([r[k] for r in rows]) for k in rows[0] if k!="case"}
    atomic_json(out/"summary.json",stats)
    atomic_json(out/"backend.json",dict(gpu=gpu,jax=engine.jax.__version__,reused=32))
    report_bundle(out,["revision.txt","model_run.json","selected.json","torch.json","backend.json",
                       "curve.csv","cases.csv","summary.json"])
    atomic_json(out/"complete.json",dict(cases=len(rows),**read_json(out/"analysis_receipt.json")))
    print("H_OK",arm,len(rows),flush=True)


if __name__=="__main__":
    report(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
