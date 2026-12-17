"""Case-matched reduction and portable anonymous masks; CPU only."""
import math
from pathlib import Path
import sys
import numpy as np
from .cross_lock import artifact,fetch,read
from .fusion_eval import REF, reference_result, quality
from .student_protocol import report_bundle
from .preparation.common import digest,atomic_json,read_json
from .predict_report import table
from .provenance import sha256
from .speedbench import fingerprint
from .hset_report import chosen

RUNS={"real1":1977746,"dist1":1977747,"continue1":1977748,"real2":1977750,"dist2":1977752}
CODES=np.array([[math.comb(j,i) for j in range(112)] for i in range(1,15)],dtype="<u8")


def ranks(mask):
    if mask.dtype!=bool or mask.shape[1]!=112 or not (mask.sum(1)==14).all():
        raise ValueError("budget")
    idx=np.nonzero(mask)[1].reshape(-1,14)
    return CODES[np.arange(14),idx].sum(1,dtype="<u8")


def verify(folder,count,order):
    rec=read_json(folder/"complete.json")
    meta=read_json(folder/"backend.json")
    if (rec["sha256"]!=sha256(folder/"analysis.tar.gz") or rec["rows"]!=count*len(meta["arms"])
        or meta["n"]!=count or meta["order"]!=digest(order[:count])
        or sha256(folder/"frames.npz")!=meta["sha"] or meta["gpu"]!="NVIDIA L20"):
        raise ValueError(folder.name)
    for name,check in rec["members"].items():
        if sha256(folder/name)!=check:
            raise ValueError(name)
    return meta


def missing_pairs(pairs):
    from itertools import combinations
    counted={frozenset(row) for row in pairs}
    return [(u,v) for u,v in combinations(
        ("real1","dist1","continue1","score","empirical","template","f0"),2)
        if frozenset((u,v)) not in counted]


def reduce(out,data,missing=False):
    shared=out.parent/("flow-student-belief-fusion-ref-1977700")
    info=read_json(shared/"model_run.json")
    names=info["names"]
    origins={"ref":verify(shared,160,names)}
    jobs={}
    for arm,jid in RUNS.items():
        if missing and arm.endswith("2"):
            continue
        root=out.parent/f"flow-student-belief-fusion-{arm}-{jid}"
        spec=read_json(root/"model_run.json")
        if spec["shared"]!=digest(info) or spec["arm"]!=arm:
            raise ValueError("contract")
        origins[arm]=verify(root,spec["limit"],names)
        jobs[arm]=(root,chosen(root),spec["limit"])
    pairs=[("real1","dist1"),("real2","dist2"),("empirical","template"),
           ("real1","continue1"),("dist1","continue1"),("continue1","score"),
           ("real1","score"),("dist1","score"),("score","f0"),("real1","f0"),
           ("empirical","f0"),("template","f0"),("real2","score"),("dist2","score")]
    if missing:
        pairs=missing_pairs(pairs)
        if len(pairs)!=10:
            raise ValueError("primary coverage")
    rows=[]
    indexes=[]
    packed=[]
    for i,n in enumerate(names):
        if fingerprint(data/"val"/n)!=info["files"][n]:
            raise ValueError("changed input")
        x,a,src=read(shared,data,n,info)
        recs={arm:reference_result(shared,n,src,arm) for arm in REF}
        for arm,(root,rec,limit) in jobs.items():
            if i>=limit:
                continue
            fp=artifact(root,"actions_"+arm,n)
            key=digest([src,rec,arm,sha256(fp)])
            r=fetch(artifact(root,"replay_"+arm,n),key)
            if not np.array_equal(r["masks"],fetch(fp,digest([src,rec,arm]))["mask"]):
                raise ValueError("wrong mask")
            recs[arm]=r
        errors={}
        for arm,r in recs.items():
            if (not np.array_equal(r["keys"],recs["f0"]["keys"]) or
                not np.array_equal(r["images"][0],a["prediction"])):
                raise ValueError("noise or cold")
            errors[arm]=abs(x[1:]-r["images"][1:]).mean(axis=(1,3))
            if missing:
                continue
            packed.append(ranks(r["masks"]))
            indexes.append(dict(case=i,arm=arm,frames=len(x)))
        for u,v in pairs:
            if u not in recs:
                continue
            union=(recs[u]["masks"]|recs[v]["masks"])[1:]
            l,r=[np.mean((errors[k]*(~union)).sum(1)/(~union).sum(1)) for k in (u,v)]
            rows.append(dict(case=i,arm=u,control=v,left=l,right=r,delta=l-r,overlap=28-union.sum(1).mean()))
        print("REDUCE",i+1,flush=True)
    table(out/"common.csv",rows)
    if missing:
        atomic_json(out/"sources.json",dict(shared=digest(info),origins=origins,order=digest(names),pairs=pairs))
        report_bundle(out,["sources.json","common.csv"])
        atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
        print("ADDITIONAL_PAIRS_OK",len(rows))
        return
    table(out/"index.csv",indexes)
    np.concatenate(packed).astype("<u8").tofile(out/"actions.bin")
    atomic_json(out/"sources.json",dict(jobs=RUNS,arms=origins,order=digest(names),
                    action_sha=sha256(out/"actions.bin"),bytes=(out/"actions.bin").stat().st_size))
    report_bundle(out,["index.csv","sources.json","common.csv"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("REDUCE_OK",len(rows),len(indexes))


if __name__=="__main__":
    reduce(*map(Path,sys.argv[1:]))
