"""Validate signed sparse-stream-v1 result directories. CPU only, no inference.

python scripts/rb_protocol.py RESULT ... --out NEW_DIR [--require group/arm/seed ...]
"""
import csv,hashlib,json,argparse
from pathlib import Path
import numpy as np

TEST="baaa65f524303d2d7646f9f32ee04d86ebeb97737b0340487946303bdfaba0ba"
Q="all_psnr all_ssim all_mae all_unobserved_mae all_temporal_mae warm_psnr lag1_psnr tail_psnr".split()
T="cold_ms first_warm_ms decision_ms update_read_ms steady_ms wall_s".split()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def table(p):
    with p.open(encoding="utf-8-sig") as stream:return list(csv.DictReader(stream))


def write(p,rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def receipt(p):
    archive=p/"analysis.tar.gz"
    if (p/"complete.json").exists():
        rec=read(p/"complete.json")
        if rec!=read(p/"analysis_receipt.json"):raise ValueError("receipts differ")
    else:rec=read(p/"remote_receipt.json")
    if sha(archive)!=rec["sha256"] or any(sha(p/k)!=h for k,h in rec["members"].items()):
        raise ValueError("archive/member digest")
    return rec


def timing(t,rows,mode,old,p):
    name="wall_fps" if old else "fps"
    t=[r for r in t if r["mode"]==mode]
    times={r["metric"]:r for r in t}
    aliases={"serial_ms":"steady_ms","sample_read_ms":"update_read_ms"}
    if old:
        v=np.array([float(r["first_warm_ms"]) for r in rows])
        times["first_warm_ms"]=dict(n=len(v),mean=v.mean(),p50=np.median(v),p95=np.quantile(v,.95),
                                   p99=np.quantile(v,.99),maximum=v.max())
        if (p/"cases/000.json").is_file():
            data=[np.asarray(read(p/f"cases/{i:03}.json")["times"][mode]["dt"]) for i in range(500)]
            if [len(x) for x in data]!=[int(r["frames"]) for r in rows]:raise ValueError("old frames")
            a=np.concatenate([x[2:] for x in data])
            for key,v in zip(("decision_ms","sample_read_ms","serial_ms","cold_ms","wall_s"),
                [*a.T,[x[0,2] for x in data],[float(r["wall_s"]) for r in rows]]):
                if abs(np.mean(v)-float(times[key]["mean"]))>1e-7:raise ValueError("raw timing does not match")
                times[key].update(p99=np.quantile(v,.99),maximum=np.max(v))
    stats=dict(fps=float(times["wall_s"][name]))
    for key,r in times.items():
        k=aliases.get(key,key)
        count=500 if k in ("cold_ms","first_warm_ms","wall_s") else 87167
        if k in T and int(r["n"])!=count:raise ValueError("timing denominator")
        for f in ("mean","p50","p95","p99","maximum"):
            if r.get(f) is not None:stats[k+("_"+f if f!="mean" else "")]=float(r[f])
    if any(k not in stats or stats[k]<=0 for k in T):raise ValueError("missing timing")
    if abs(stats["decision_ms"]+stats["update_read_ms"]-stats["steady_ms"])>1e-5:
        raise ValueError("incompatible clocks")
    if abs(stats["wall_s"]*500*stats["fps"]-88167)>.01:raise ValueError("fps")
    return stats


def check(rows):
    if (len(rows)!=500 or [int(r["case"]) for r in rows]!=list(range(500))
        or sum(int(r["frames"]) for r in rows)!=88167
        or any(int(r["lines"])!=14 or float(r["projection"])!=0 or len(r["mask"])!=64 for r in rows)):
        raise ValueError("coverage, budget or projection")
    q={k:np.mean([float(r[k]) for r in rows]) for k in Q}
    if not np.isfinite(list(q.values())).all():raise ValueError("quality")
    return q


def collect(p,partial=False):
    cfg=read(p/"model_run.json")
    if partial:
        if (p.name!="flow-student-belief-rb-std-classic-2036698" or
            sha(p/"model_run.json")!="fc0c0485be2b35af7ef157da7f928f26616bf9968233088290f9f105d8ff88bd" or
            sha(p/"device.json")!="c5b37e0718d70fbeb50c4a06d161c4e79a8c261d40b52fed39f6056378dec162"):
            raise ValueError("classic parent identity")
        # Parent never reached a group receipt. Verify each completed child independently.
        cfg["items"]=cfg["items"][:5]
        rec={"sha256":None}
    else:
        rec=receipt(p)
        if cfg.get("reuse_classic"):
            prior=p.parent/"flow-student-belief-rb-std-classic-2036698"
            src=read(prior/"model_run.json")
            if (cfg["reuse_classic"]!=2036698 or cfg["items"]!=src["items"][5:] or
                any(cfg[k]!=v for k,v in src.items() if k not in ("items","revision"))):
                raise ValueError("different recovery contract")
            yield from collect(prior,partial=True)
    if (cfg.get("test")!=TEST or cfg.get("precision")!="FP32" or
        read(p/"device.json")["gpu"]!="NVIDIA RTX A6000"):raise ValueError("protocol")
    old=rec["sha256"]=="c281f510dc0d4398d68293b2676e54d6a3de70f79bd02cfd37c671e5c3829a54"
    if not old and (cfg.get("protocol")!="sparse-stream-v1" or cfg.get("cold_cache") is not False):
        raise ValueError("unknown start")
    groups=[]
    if old:groups.append(("anchor","bfmem",811,2017792,p,["immediate","lag1"]))
    elif "items" not in cfg:
        inc=cfg["arm"].startswith("inc-")
        group="memory" if cfg["arm"] in ("pmem","umem") else "increment" if inc else "matched"
        groups.append((group,cfg["arm"][4:] if inc else cfg["arm"],
                       811,cfg["source"],p,["now","late"]))
    else:
        for a,s,j in cfg["items"]:
            f=p/f"{a}-{s}"
            sub=read(f/"model_run.json")
            if sub["protocol"]!=sha(p/"model_run.json") or sub["arm"]!=a or sub["seed"]!=s:
                raise ValueError("reader identity")
            if sub["modes"]!=(["now","late"] if sub["delay_applicable"] else ["now"]):
                raise ValueError("delay contract")
            groups.append((cfg["group"],a,s,j,f,sub["modes"]))
    for g,a,s,j,f,modes in groups:
        if partial:rec=receipt(f)
        setup=read(f/"startup.json")
        cases=table(f/"cases.csv")
        times=table(f/"summary.csv")
        if set(r["mode"] for r in cases)!=set(modes):raise ValueError("missing mode")
        reference=None
        for mode in modes:
            rows=sorted((r for r in cases if r["mode"]==mode),key=lambda r:int(r["case"]))
            quality=check(rows)
            trace=[(r["frames"],r["mask"]) for r in rows]
            if reference is not None and reference!=trace:raise ValueError("actions changed")
            reference=trace
            tm=timing(times,rows,mode,old,f)
            if not np.isfinite(list(tm.values())+[setup[k] for k in ("load_s","capture_s","warmup_s")]).all():
                raise ValueError("nonfinite timing")
            wait=int(mode in ("late","lag1"))
            if not old and any(int(r["wait_frames"])!=wait for r in rows):raise ValueError("wait")
            missing=",".join(k+"_p99" for k in T if k+"_p99" not in tm)
            yield dict(key=f"{g}/{a}/{s}",mode="late" if wait else "now",wait_frames=wait,
                delay_supported=int(len(modes)==2),source=j,job=2032220 if old else p.name.split("-")[-1],
                protocol="sparse-stream-v1",device="NVIDIA RTX A6000",precision="FP32",cold_cache=False,
                cases=500,frames=88167,steady_frames=87167,lines=14,projection=0,
                action_digest=hashlib.sha256(json.dumps(trace).encode()).hexdigest(),
                **quality,**tm,**setup,missing=missing,revision=cfg["revision"],archive=rec["sha256"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path,nargs="+")
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--require",nargs="*",default=[])
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    rows,issues=[],[]
    seen=set()
    for p in args.results:
        try:
            records=list(collect(p))
            if not records:raise ValueError("empty")
            for r in records:
                k=r["key"],r["mode"]
                if k in seen:raise ValueError("duplicate "+str(k))
                seen.add(k)
                if r["missing"]:issues.append(dict(source=p.name,problem=r["missing"]))
            rows.extend(records)
        except Exception as e:issues.append(dict(source=p.name,problem=str(e)))
    for k in sorted(set(args.require)-{r["key"] for r in rows}):issues.append(dict(source=k,problem="absent"))
    write(out/"uniform.csv",rows)
    write(out/"missing.csv",issues or [dict(source="all",problem="none")])
    print("UNIFORM",len(rows),"issues",len(issues))
    if issues:raise SystemExit(1)


if __name__=="__main__":main()
