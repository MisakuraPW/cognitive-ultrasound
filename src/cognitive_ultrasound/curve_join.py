"""Assemble only all six uncut native test shards; paired inference unit = video."""
import csv
import hashlib
import sys
from pathlib import Path
import numpy as np
from .phase3_testcurve import split,MANIFEST,PARTS,DEVICES,check_device,c,sha256,atomic_json,read_json,digest


def validate(rows,lengths):
    expected={(i,k,g) for i in range(len(lengths)) for k,g in c.ARMS}
    for r in rows:
        i,k,g=(int(r[s]) for s in ("case","steps","dps"))
        if (i,k,g) not in expected:raise ValueError("duplicate/unknown video or arm")
        expected.remove((i,k,g))
        if (not np.isfinite(list(r.values())).all() or r["frames"]!=lengths[i]
                 or r["warm"]!=lengths[i]-1 or r["common"]!=lengths[i]-3 or r["lines"]!=14):
            raise ValueError("frame or budget mismatch")
    if expected:raise ValueError("missing results")


def intervals(rows):
    n=len(rows)//len(c.ARMS)
    measures=("all_psnr","all_ssim","all_mae","all_unobserved_mae","now_psnr",
              "now_ssim","now_unobserved_mae","ms","same_psnr","middle_psnr","lag2_psnr",
              "blend_psnr","triple_psnr")
    arms={}
    for k,g in c.ARMS:
        a=sorted([r for r in rows if r["steps"]==k and r["dps"]==g],key=lambda r:r["case"])
        arms[k,g]=np.array([[r[s] for s in measures] for r in a])
    out=[]
    rng=np.random.default_rng(20261126)
    weight=rng.multinomial(n,np.full(n,1./n),size=4000)/n
    def add(x,k,g,ref,names):
        x=x.reshape(n,-1)
        ci=np.quantile(weight@x,[.025,.975],axis=0)
        for j,s in enumerate(names):
            out.append(dict(steps=k,dps=g,reference=ref,metric=s,n=n,delta=x[:,j].mean(),
                lower=ci[0,j],upper=ci[1,j],positive=int((x[:,j]>0).sum()),q05=np.quantile(x[:,j],.05)))
    for (k,g),v in arms.items():
        add(v,k,g,"absolute",measures)
        for a,b in dict.fromkeys([(50,50),(k,k)]):
            if (k,g)!=(a,b):add(v-arms[a,b],k,g,f"{a}/{b}",measures)
        for metric in ("middle","lag2","blend","triple"):
            for s in c.KEYS:
                diff=[r[metric+"_"+s]-r["same_"+s] for r in rows if (r["steps"],r["dps"])==(k,g)]
                add(np.array(diff),k,g,"same target immediate",[metric+"_"+s])
    return out


def figure(out,rows,device="NVIDIA L20"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9,"svg.fonttype":"none","pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(9,6.1),layout="constrained")
    for ax,(metric,title) in zip(axes.flat,[("all_psnr","A    PSNR (dB)"),("all_ssim","B    SSIM"),
               ("all_unobserved_mae","C    MAE on unmeasured lines"),("ms","D    Steady warm frame (ms)")]):
        for dense,color,marker in [(True,"#155B78","o"),(False,"#B54C24","D")]:
            a=sorted([r for r in rows if r["metric"]==metric and r["reference"]=="absolute"
                      and (r["steps"]==r["dps"])==dense],key=lambda x:x["steps"])
            x=np.array([r["steps"] for r in a],float)
            if not dense:x*=np.array([.92,.9,1.1,.93])
            y=np.array([r["delta"] for r in a])
            ax.errorbar(x,y,yerr=np.maximum(0,[y-[r["lower"] for r in a],[r["upper"] for r in a]-y]),
                marker=marker,color=color,capsize=2,ms=4,lw=1.4,ls="-" if dense else "none")
            if not dense:
                for xx,yy,r in zip(x,y,a):
                    ax.annotate(f'{r["steps"]}/{r["dps"]}',(xx,yy),xytext=(2,-12 if xx<16 else 7),
                                textcoords="offset points",color=color,fontsize=7)
        ax.set_xscale("log")
        ax.set_xticks(sorted(c.DENSE),labels=list(map(str,sorted(c.DENSE))))
        ax.set_title(title,loc="left",fontweight="bold")
        ax.set_xlabel("Warm steps")
        ax.grid(axis="y",alpha=.2)
        ax.margins(y=.2,x=.1)
    fig.suptitle("Native CASL   /   "+device+"   /   500 full videos     •     DPS every step (blue) or steps / DPS (orange)     •     95% CI",fontsize=10)
    for ext in ("svg","pdf","png"):fig.savefig(out/("curve."+ext),dpi=350)
    plt.close(fig)


def portable(out,files,chunk=17640):
    # Internal member hashes plus independently verifiable ranges for a resumable download.
    c.report_bundle(out,files)
    rec=read_json(out/"analysis_receipt.json")
    with (out/"analysis.tar.gz").open("rb") as stream:
        blocks=[hashlib.sha256(data).hexdigest() for data in iter(lambda:stream.read(chunk),b"")]
    atomic_json(out/"chunks.json",dict(file="analysis.tar.gz",chunk=chunk,hashes=blocks,
                                      sha256=rec["sha256"],size=(out/"analysis.tar.gz").stat().st_size))
    return rec


def main(out,ids,card="L20"):
    if len(ids)!=PARTS or len(set(ids))!=PARTS:raise ValueError("missing or repeated shard")
    prefix="phase3-testcurve-a6000-" if card=="A6000" else "phase3-testcurve"
    device=None
    rows=[]
    protocol=None
    pools={kg:[] for kg in c.ARMS}
    for b,job in enumerate(ids):
        p=out.parent/f"{prefix}{b}-{job}"
        rec=read_json(p/"complete.json")
        if rec["sha256"]!=sha256(p/"analysis.tar.gz") or any(
                sha256(p/f)!=h for f,h in rec["members"].items()):raise ValueError("shard receipt")
        info=read_json(p/"protocol.json")
        current=read_json(p/"device.json")
        check_device(current,card)
        if device is None:device=current
        run=read_json(p/"run.json")
        if (device!=current or run["protocol"]!=digest(info) or
            info["cold"]!=f"500 fresh {card} per video" or
            (card=="A6000" and info.get("device")!=DEVICES[card]) or
            info["particles"]!=2 or info["budget"]!=14 or info["precision"]!="FP32" or
            info["window"]!=3 or info["acquisition"]!="autonomous" or
            info["schedule"]!=[dict(steps=k,dps=g,indices=c.guidance_indices(k,g).tolist()) for k,g in c.ARMS]):
            raise ValueError("incompatible GPU or protocol")
        if protocol is None:protocol=info
        lengths=info["lengths"]
        if (info!=protocol or info["source"]!=MANIFEST or info["split"]!="test" or info["cap"] is not None
            or len(lengths)!=500 or sum(lengths)!=88167 or run["part"]!=b):raise ValueError("protocol")
        with (p/"cases.csv").open(encoding="utf-8-sig") as f:
            group=[{s:float(v) for s,v in r.items()} for r in csv.DictReader(f)]
        if any(r["shard"]!=b for r in group) or set(r["case"] for r in group)!=set(split(lengths)[b]):raise ValueError("shard")
        rows+=group
        for r in group:
            i,k,g=(int(r[s]) for s in ("case","steps","dps"))
            path=p/"cases"/f"{i:03}"/f"s{k}_g{g}.npz"
            if read_json(path.with_suffix(".json"))["sha256"]!=sha256(path):raise ValueError("timing receipt")
            with np.load(path) as f:pools[k,g].append(f["timing"][1:,1]*1000)
    validate(rows,lengths)
    summary=[]
    for k,g in c.ARMS:
        a=[r for r in rows if r["steps"]==k and r["dps"]==g]
        pool=np.concatenate(pools[k,g])
        if len(pool)!=87167:raise ValueError("steady count")
        row={s:np.mean([r[s] for r in a]) for s in a[0] if s not in ("case","steps","dps","shard","first_case","frames","warm","common")}
        stable=[r for r in a if not r["first_case"]]
        summary.append(dict(steps=k,dps=g,cases=len(a),frames=88167,warm=87667,common=86667,
             first_warm_excl_setup_ms=np.mean([r["first_ms"] for r in stable]),
             cold_excl_setup_s=np.mean([r[f"cold_{card.lower()}_s"] for r in stable]),
             pooled_p50=np.median(pool),pooled_p95=np.percentile(pool,95),pooled_ms=pool.mean(),
             fps=1000/pool.mean(),**row))
    ci=intervals(rows)
    c.table(out/"cases.csv",rows)
    c.table(out/"summary.csv",summary)
    c.table(out/"paired.csv",ci)
    atomic_json(out/"source.json",dict(shards=ids,protocol=protocol,device=device,
        merger=(out/"revision.txt").read_text().strip()))
    figure(out,ci,DEVICES[card])
    files=["source.json","cases.csv","summary.csv","paired.csv","curve.svg","curve.pdf","curve.png"]
    if card=="A6000":
        from .curve_frontier import summarize, figure as draw_front
        stats=summarize(rows)
        c.table(out/"pareto.csv",stats)
        draw_front(out,stats,DEVICES[card])
        files.extend(["pareto.csv","pareto.svg","pareto.pdf","pareto.png"])
        print("PARETO_OK",len(stats),flush=True)
    atomic_json(out/"complete.json",portable(out,files))
    print("TEST500_OK",len(rows),flush=True)


if __name__=="__main__":
    a6000=sys.argv[2]=="--a6000"
    main(Path(sys.argv[1]),list(map(int,sys.argv[3:] if a6000 else sys.argv[2:])),
         "A6000" if a6000 else "L20")
