"""Frozen native CASL test500. No FM or development trajectories."""
import sys
from pathlib import Path
from time import perf_counter as clock

import numpy as np
from . import phase3_curve as c
from .hybrid_contract import official_seed
from .student_protocol import frames_for, verified_teacher
from .preparation.common import atomic_json, read_json, digest
from .provenance import sha256

MANIFEST="600c0fcc229229bd1b4676625cf41a3515e68813994d982da49fdfa6341cc868"
PARTS=6


def split(lengths):
    groups=[[] for _ in range(PARTS)]
    load=[0]*PARTS
    for i in sorted(range(len(lengths)),key=lambda j:-lengths[j]):
        b=load.index(min(load))
        groups[b].append(i)
        load[b]+=lengths[i]-1
    return [sorted(g) for g in groups]


def manifest(jobs,data,ckpt):
    t=verified_teacher(jobs/"flow-student-1024-teacher-1937651")
    names=t["groups"]["test"]
    lengths=[t["files"][n]["count"] for n in names]
    if (digest(t)!=MANIFEST or len(set(names))!=len(names) or len(names)!=500
            or sum(lengths)!=88167 or min(lengths)<4 or
            set(names)!={p.name for p in (data/"test").glob("*.hdf5")}):
        raise ValueError("test cohort changed")
    if {p.relative_to(ckpt).as_posix():sha256(p) for p in ckpt.rglob("*") if p.is_file()}!=t["official"]:
        raise ValueError("CASL weight mismatch")
    return t,names,lengths


DEVICES={"A6000":"NVIDIA RTX A6000","L20":"NVIDIA L20"}


def check_device(device, card):
    if card not in DEVICES or device["gpu"]!=DEVICES[card] or device["precision"]!="highest":
        raise ValueError(f"expected {card} FP32, got {device}")


def enrich(i,k,g,result,cold,n,cold_q,card="L20"):
    row=c.row_for(i,k,g,result,cold,n)
    row["frames"]=n
    row[f"cold_{card.lower()}_s"]=row.pop("cold_archive_s")
    row["warm_total_s"]=result["timing"][:,1].sum()
    row["lag2_psnr"]=result["late2"][0]
    for j,key in enumerate(c.KEYS):
        row["lag2_"+key]=result["late2"][j]
        row["all_"+key]=(row["now_"+key]*(n-1)+cold_q[j])/n
    if not np.isfinite(list(row.values())).all():
        raise ValueError("invalid row")
    return row


def main(out,data,ckpt,b,card="L20"):
    start=clock()
    t,names,lengths=manifest(out.parent,data,ckpt)
    ids=split(lengths)[b]
    protocol=dict(revision=(out/"revision.txt").read_text().strip(),source=MANIFEST,
        names=digest(names),lengths=lengths,split="test",cap=None,seed=t["seed"],
        casl=c.CASL_COMMIT,zea=c.ZEA_COMMIT,weights=digest(t["official"]),window=3,
        cold=f"500 fresh {card} per video",particles=2,precision="FP32",budget=14,read_particle=0,
        schedule=[dict(steps=k,dps=g,indices=c.guidance_indices(k,g).tolist()) for k,g in c.ARMS],
        lag1_blend=[.25,.75],lag2_triple="uniform",parts=PARTS,assignment=split(lengths),
        warm_noise_index=449,steady="drop first warm per video",acquisition="autonomous")
    if card=="A6000":protocol["device"]=DEVICES[card]
    path=out/"protocol.json"
    if path.exists() and read_json(path)!=protocol:raise ValueError("protocol mismatch")
    atomic_json(path,protocol)
    proto=digest(protocol)
    engines,rows,setup={},{},{}
    def engine(k,g):
        if (k,g) not in engines:
            at=clock()
            e=engines[k,g]=c.CurveEngine(ckpt,k,g)
            device=e.jax.devices()[0]
            actual=dict(gpu=device.device_kind,jax=e.jax.__version__,precision=str(e.jax.config.jax_default_matmul_precision))
            check_device(actual,card)
            if device.platform!="gpu" or (card=="A6000" and len(e.jax.devices())!=1):
                raise ValueError(actual)
            path=out/"device.json"
            if path.exists() and read_json(path)!=actual:raise ValueError("device mismatch")
            atomic_json(path,actual)
            setup[f"{k}_{g}"]=clock()-at
        return engines[k,g]

    print("TEST500",b,len(ids),sum(lengths[i] for i in ids),proto,flush=True)
    for j,i in enumerate(ids):
        n=names[i]
        x=frames_for(data,"test",n)
        if len(x)!=lengths[i] or c.fingerprint(data/"test"/n)!=t["files"][n]["file"]:
            raise ValueError("HDF5 or frame count mismatch")
        seed=official_seed(t["seed"],n)
        folder=out/"cases"/f"{i:03}"
        p=folder/"cold.npz"
        key=digest([proto,i,seed])
        cold=c.fetch(p,key)
        if cold is None:
            cold=engine(50,50).cold(x[0],seed)
            c.commit_array(p,cold,source=key)
        np.testing.assert_array_equal(cold["measurement"],c.sample(x[0],cold["mask"]))
        np.testing.assert_array_equal(cold["valid"],[False,False,True])
        if int(cold["seed"])!=seed:raise ValueError("cold seed")
        cold_q=c.metrics(cold["prediction"][None],x[:1],cold["mask"][None])[0]
        tag=sha256(p)
        keys=None
        offset=i%len(c.ARMS)
        for k,g in c.ARMS[offset:]+c.ARMS[:offset]:
            dest=folder/f"s{k}_g{g}.npz"
            ident=digest([key,tag,k,g])
            r=c.fetch(dest,ident)
            if r is None:
                r=c.run_case(engine(k,g),x,cold,extra_reads=True)
                c.commit_array(dest,r,source=ident)
            if keys is not None:np.testing.assert_array_equal(keys,r["keys"])
            keys=r["keys"]
            row=enrich(i,k,g,r,cold,len(x),cold_q,card)
            row.update(shard=b,first_case=int(j==0))
            rows[i,k,g]=row
            if j==0:print("CHECK",k,g,row["ms"],row["all_psnr"],flush=True)
        print("TEST_PROGRESS",b,j+1,len(ids),i,len(x),round(clock()-start,2),flush=True)
        c.table(out/"progress.csv",list(rows.values()))
    c.table(out/"cases.csv",list(rows.values()))
    atomic_json(out/"run.json",dict(part=b,elapsed=clock()-start,setup=setup,protocol=proto,
                                   cases=len(ids),rows=len(rows),frames=sum(lengths[i] for i in ids)))
    c.report_bundle(out,["revision.txt","device.json","run.json","protocol.json","cases.csv"])
    atomic_json(out/"complete.json",dict(csv=sha256(out/"cases.csv"),**read_json(out/"analysis_receipt.json")))
    print("TEST_SHARD_OK",b,len(rows),flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:4]),int(sys.argv[4]),*sys.argv[5:])
