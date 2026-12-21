"""Whole-sequence, paired, frozen 1-particle CASL. Four protocols per case."""
from pathlib import Path
import sys
from time import perf_counter as clock
import numpy as np
from .rb_cohort import (Cohort,lock_run,READER,PREFIX,SEAL,read_json,sha256,digest,
                        atomic_json,table,report_bundle)
from .rb_metrics import sections
from .rb_diffusion import (raw,SingleReplay,kernel,replay,restore_windows,ARCH,fetch)

LIVE=2023154
ARMS=("dps8","dps16","mean8","bf8")


def ids(shard):
    if shard not in (0,1):raise ValueError("shard")
    return list(range(shard,400,2))


def attach(group,live,lsig,i,a,key):
    identity=digest([lsig,i,group.idx["eval"][i]])
    meta=read_json(live/"cases"/f"{i:03}.json")
    p=live/"bf"/f"{i:03}.npz"
    if meta["identity"]!=identity or meta["cold"]!=key or sha256(p)!=meta["sha"]:
        raise ValueError("private state lineage")
    a["bf"]=fetch(p,identity)["pred"]
    if a["bf"].shape!=a["y"].shape or not np.isfinite(a["bf"]).all():
        raise ValueError("invalid BFmem")
    np.testing.assert_array_equal(a["bf"]*a["mask"][:,None],a["y"])
    return meta


def canonical(a):
    # phase3_readout.case and simulator reveal use positive zero for absent pixels.
    # Multiplication by a boolean leaves negative zero in the reconstructed cache.
    y=np.where(a["mask"][:,None],a["y"],np.float32(0))
    np.testing.assert_array_equal(y,a["y"])
    return y


def solve(a,cold,key,i,old,eng,paths,meta):
    audit=dict(case=i,frames=len(a["label"]),mask=raw(a["mask"]))
    y=canonical(a)
    audit["normalized_negative_zeros"]=int(np.count_nonzero(np.signbit(y)!=np.signbit(a["y"])))
    a=dict(a,y=y)
    outputs={}
    for steps in (8,16):
        r=eng[steps].run(cold,a["mask"],a["y"][...,None])
        if steps==8:
            keys=r["particle_keys"]
            outer=r["keys"]
            audit["particle_keys"]=raw(keys)
            if i<96:
                n=min(len(a["mask"]),64)
                archived=restore_windows(old,outer[:n-1],key,a["mask"][:n],cold,a["y"][:n,...,None],i)
        else:
            np.testing.assert_array_equal(r["particle_keys"],keys)
            np.testing.assert_array_equal(r["keys"],outer)
        if i<96:
            ref=archived[steps][0]
            np.testing.assert_array_equal(ref["particle_keys"],keys[:n-1])
            audit[f"prefix{steps}"]=float(abs(r["windows"][:n]-ref["windows"]).max())
        outputs[f"dps{steps}"]=r["windows"][...,-1],r["step_s"]
    for name in paths:
        outputs[name]=replay((name,paths[name]),a,cold,keys)
    vals=[]
    for arm,(img,dt) in outputs.items():
        if len(dt)!=len(img)-1:raise ValueError("warm timings")
        np.testing.assert_array_equal(img[0],cold["resume_posterior_samples"][0,...,-1])
        y=np.where(a["mask"][:,None],a["y"],img)
        more=meta["timing"]["readout_s"] if arm=="bf8" else 0
        steps=16 if arm=="dps16" else 8
        for row in sections(a["label"],y,a["mask"],a["z"],np.r_[0.,dt]):
            vals.append(dict(case=i,arm=arm,frames=len(img),nfe=steps,backward=steps,
                             first_warm_ms=1000*dt[0],bf_full_warm_s=more,**row))
    return vals,audit


def main(out,data,checkpoint,shard):
    start=clock()
    group=Cohort(out,data)
    live=out.parent/f"{PREFIX}live-{LIVE}"
    previous=read_json(live/"model_run.json")
    old=out.parent/"phase3-readout-2009130"
    if (sha256(live/"model_run.json")!=read_json(live/"complete.json")["members"]["model_run.json"]
        or previous["reader"]!=READER or previous["trajectory"]!=SEAL or
        sha256(old/"protocol.json")!=ARCH or
        {p.relative_to(checkpoint).as_posix():sha256(p) for p in checkpoint.rglob("*") if p.is_file()}!=group.info["official"]):
        raise ValueError("weight or archive mismatch")
    sig=lock_run(out,shard=shard,arms=list(ARMS),live=LIVE,reader=READER,archive=ARCH,particle=0,
                 initial_step=450,cold="reused",observed_projection="explicit mask",weight=.25)
    eng={k:SingleReplay(checkpoint,k) for k in (8,16)}
    gpu=eng[8].jax.devices()[0].device_kind
    if gpu!="NVIDIA RTX A6000":raise ValueError(gpu)
    atomic_json(out/"device.json",dict(device=gpu))
    paths={a:kernel(eng[8],a) for a in ARMS[2:]}
    rows,checks=[],[]
    for j,i in enumerate(ids(shard)):
        p=out/"cases"/f"{i:03}.json"
        identity=digest([sig,i,group.idx["eval"][i]])
        if not p.exists():
            a=group.case(i)
            cold,key=group.cold(i,a)
            meta=attach(group,live,digest(previous),i,a,key)
            values,audit=solve(a,cold,key,i,old,eng,paths,meta)
            atomic_json(p,dict(identity=identity,values=values,audit=audit))
        rec=read_json(p)
        if rec["identity"]!=identity:raise ValueError("resume")
        rows.extend(rec["values"])
        checks.append(rec["audit"])
        if j<2 or (j+1)%8==0:print("BACK",shard,j+1,round(clock()-start,1),checks[-1].get("prefix8"),flush=True)
    for arm in ARMS:
        full=[r for r in rows if r["arm"]==arm and r["segment"]=="full"]
        if [r["case"] for r in full]!=ids(shard) or any(
              r["warm"]!=group.idx["eval"][r["case"]]["frames"]-1 or r["actual_lines"]!=14 or
              r["observed_max_error"]!=0 for r in full):
            raise ValueError("coverage")
    table(out/"cases.csv",rows)
    table(out/"audit.csv",checks)
    atomic_json(out/"run.json",dict(wall_s=clock()-start,frames=sum(q["frames"] for q in checks)))
    report_bundle(out,["model_run.json","run.json","cases.csv","audit.csv","device.json"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("BACK_OK",shard,len(rows),flush=True)


if __name__=="__main__":main(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
