"""Read-only, stdlib-only reduction on a Slurm CPU. No images or identifiers."""
import csv
import json
import hashlib
import math
from pathlib import Path
import sys
import tarfile
from collections import defaultdict


def sha(x):
    return hashlib.sha256(x).hexdigest()


def verify(d):
    r=json.loads((d/"complete.json").read_bytes())
    archive=d/"analysis.tar.gz"
    if r!=json.loads((d/"analysis_receipt.json").read_bytes()) or sha(archive.read_bytes())!=r["sha256"]:
        raise ValueError("archive hash")
    with tarfile.open(archive) as tar:
        if json.load(tar.extractfile("SHA256.json"))!=r["members"]:raise ValueError("receipt")
        for k,h in r["members"].items():
            if sha(tar.extractfile(k).read())!=h or sha((d/k).read_bytes())!=h:raise ValueError(k)
    return r


def summarize(d):
    r=verify(d)
    cfg=json.loads((d/"model_run.json").read_bytes())
    task=d.name.split("belief-rb-")[1].rsplit("-",1)[0]
    job=d.name.rsplit("-",1)[1]
    if cfg["revision"]!=(d/"revision.txt").read_text().strip():raise ValueError("revision")
    best={}
    if "selected.json" in r["members"]:best=json.loads((d/"selected.json").read_bytes())
    if task=="hot":
        print("HOT",job,r["sha256"],json.loads((d/"run.json").read_bytes()))
        print((d/"summary.csv").read_text(encoding="utf-8-sig"))
        return
    for k in ("cases.csv","test.csv","val.csv"):
        if k not in r["members"]:continue
        split="val" if k=="val.csv" else "test"
        n,frames=(400,67996) if split=="val" else (500,88167)
        by=defaultdict(list)
        with (d/k).open(encoding="utf-8-sig") as f:
            for v in csv.DictReader(f):
                key="/".join(str(a) for a in (v.get("arm"),v.get("seed"),v.get("rule"),v.get("method"),v.get("mode")) if a)
                by[key or task].append(v)
        for arm,rows in by.items():
            if (sorted(int(v["case"]) for v in rows)!=list(range(n)) or
                sum(int(v["frames"]) for v in rows)!=frames or
                any(float(v["projection"])!=0 or int(v["lines"])!=14 for v in rows)):raise ValueError("coverage")
            def avg(field):
                if field not in rows[0]:return "-"
                x=[float(v[field]) for v in rows if v[field]]
                if not x or not all(math.isfinite(y) for y in x):raise ValueError(field)
                return f"{sum(x)/len(x):.7f}"
            yield [job,split,arm,n,frames,best.get("epoch","-"),best.get("stop","-"),
                   *(avg(f) for f in ("all_psnr","all_ssim","all_unobserved_mae","all_temporal_mae",
                      "warm_psnr","lag1_psnr","common_psnr","tail_psnr","first_psnr","warm8_psnr",
                      "steady_ms","serial_ms","correction_ms","cold_total_ms")),r["sha256"]]


def family(task,r):
    if task=="testbank":return "bfmem-811"
    if task.startswith("test-lag"):return task[5:]
    if task.startswith("test-"):return r["arm"]+"-"+r["seed"]
    if task=="density":return "density-"+r["rule"]
    if task=="cross":return r["route"]+"/"+r["reader"]
    if task.startswith("choose-"):return "action-"+r["rule"]
    if task.startswith("cold-"):return r["method"]+"-"+r["mode"]
    return task


def summarize_pairs(root,ids):
    import os
    for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
    import numpy as np
    tables={}
    prefixes={}
    hashes={}
    for token in ids:
        d,=root.glob(f"flow-student-belief-rb-*-{int(token)}")
        receipt=verify(d)
        task=d.name.split("belief-rb-")[1].rsplit("-",1)[0]
        if json.loads((d/"model_run.json").read_bytes())["revision"]!=(d/"revision.txt").read_text().strip():
            raise ValueError("revision")
        hashes[token]=receipt["sha256"]
        if task.startswith("matched-"):
            with (d/"prefix.csv").open(encoding="utf-8-sig") as f:
                rows=list(csv.DictReader(f))
            if [(v["split"],int(v["case"])) for v in rows]!=[(k,i) for k,n in (("train",1024),("dev",100)) for i in range(n)]:
                raise ValueError("prefix order")
            key=task[:-1]
            masks=[(v["frames"],v["mask"],v["y"]) for v in rows]
            if prefixes.setdefault(key,masks)!=masks:raise ValueError("training trajectory mismatch")
        for filename in ("cases.csv","test.csv","val.csv"):
            if filename not in receipt["members"]:continue
            split="val" if filename=="val.csv" else "test"
            with (d/filename).open(encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    if task!="cross" and (int(r["lines"])!=14 or float(r["projection"])!=0):
                        raise ValueError("trajectory")
                    tables.setdefault((split,family(task,r)),[]).append(r)
    w=csv.writer(sys.stdout,lineterminator="\n")
    w.writerow("split,method,reference,metric,n,mean,delta,lo,hi,wins,p05,p95".split(","))
    for token,h in hashes.items():w.writerow(["sha",token,h])
    for split,n,total in (("test",500,88167),("val",400,67996)):
        groups={arm:g for (s,arm),g in tables.items() if s==split}
        if not groups:continue
        ref=next(iter(groups.values()))
        lengths=[int(r["frames"]) for r in ref]
        if sum(lengths)!=total:raise ValueError("frames")
        for arm,g in groups.items():
            if ([int(r["case"]) for r in g]!=list(range(n)) or [int(r["frames"]) for r in g]!=lengths):
                raise ValueError("alignment "+arm)
        boot=np.random.default_rng(88167).multinomial(n,np.ones(n)/n,size=5000)/n
        def values(g,k):
            a=np.array([float(v[k]) for v in g])
            if not np.isfinite(a).all():raise ValueError(k)
            return a
        def emit(name,base,key,a,b):
            d=a-b
            lo,hi=np.quantile(boot@d,[.025,.975])
            win=d>0 if key.endswith(("ssim","psnr")) else d<0
            w.writerow([split,name,base,key,len(a),*(f"{v:.8f}" for v in
                (a.mean(),d.mean(),lo,hi)),int(win.sum()),*np.round(np.quantile(d,[.05,.95]),8)])
        pairs=[("lag1","lag0"),("lag1","bfmem-811"),("lag0","bfmem-811"),
               ("feedback-fm","feedback-w"),("feedback-joint","feedback-fm"),
               ("feedback-fm","feedback-plain"),("feedback-fm","lag1")]
        shared=[("b2","b1"),("b2d","b2"),("b2i","b2"),("b2u","b2d"),("bs","b2u"),
                ("bset","bs"),("bs","b1"),("bwmem","b1"),("bfmem","bs"),("bfmem","bwmem"),
                ("bmum","bwmem"),("bupmem","bmum"),("bfmem","bupmem"),
                ("multi-fm","multi-w"),("multi-hist","multi-fm"),("multi-corr","multi-hist"),
                ("dual-predict","dual-carry"),("dual-predict","dual-w"),
                ("multi-corr","multi-w"),("multi-corr","bfmem"),
                ("extend-bfmem","extend-bwmem"),("extend-bfmem","bfmem"),("extend-bwmem","bwmem")]
        if "matched-jumpw" in groups:
            if not {"matched-jumpw","matched-jumpf","matched-scoref"}<=set(groups):
                raise ValueError("incomplete comparison")
            if [r["mask"] for r in groups["matched-jumpw"]]!=[r["mask"] for r in groups["matched-jumpf"]]:
                raise ValueError("jump trajectory mismatch")
            pairs.extend([("matched-jumpf","matched-jumpw"),("matched-scoref","matched-jumpf"),
                          ("matched-scoref","matched-jumpw")])
        if "matched-lastw" in groups:
            if [r["mask"] for r in groups["matched-lastw"]]!=[r["mask"] for r in groups["matched-lastf"]]:
                raise ValueError("adaptive trajectory mismatch")
            pairs.extend([("matched-lastf","matched-lastw"),("matched-lastf","matched-jumpf"),
                          ("matched-lastw","matched-jumpw"),("matched-scoref","matched-lastf")])
        pairs.extend([("matched-localf","matched-scoref"),("matched-spreadf","matched-lastf"),
                      ("matched-spreadf","matched-jumpf"),("matched-localf","matched-spreadf")])
        pairs.extend([("density-"+a,"density-"+b) for a,b in
                      [("shared","jump"),("last","jump"),("mean","jump"),("particles","jump"),
                       ("mean","last"),("particles","last"),("particles","mean")]])
        for arm in sorted(groups):
            if arm.startswith("action-") and arm!="action-score":pairs.append((arm,"action-score"))
            if arm.endswith(("-same","-grid")):pairs.append((arm,"bfmem-811"))
            if arm.endswith("-grid"):pairs.append((arm,arm[:-5]+"-same"))
        for a,b in shared:
            for seed in ("811","2718"):
                pairs.append((a+"-"+seed,b+"-"+seed))
        main=("all_psnr","all_ssim","all_unobserved_mae","all_temporal_mae","tail_psnr")
        for a,b in pairs:
            if a not in groups or b not in groups:continue
            lag=a.startswith(("lag","feedback"))
            keys=main+(("lag1_psnr","lag1_ssim","lag1_unobserved_mae","lag1_temporal_mae") if lag else ())
            if a.endswith(("-same","-grid")):keys+=("warm8_psnr","first_psnr","warm_psnr")
            if a.startswith("density-"):
                keys+=("late_all_psnr","lag1_psnr","late_lag1_psnr","late_lag1_ssim",
                       "late_lag1_unobserved_mae","now_joint_mae","late_joint_mae","late_tail_psnr")
            if a.startswith("matched-"):
                keys+=("cold_psnr","first8_psnr","worst8_psnr","late_worst8_psnr","warm_psnr",
                       "late_lag1_ssim","late_lag1_unobserved_mae","lag1_ssim","lag1_unobserved_mae")
            if a.startswith(("dual-","matched-")):
                keys+=("lag1_psnr","late_lag1_psnr","late_all_psnr","late_all_ssim",
                       "late_all_unobserved_mae","late_all_temporal_mae","late_tail_psnr")
            if a.startswith("multi-"):keys+=("d1_mae","d23_mae","d4_mae","depth0_mae","depth1_mae","depth2_mae")
            for key in keys:
                if not all(r.get(key) for g in (groups[a],groups[b]) for r in g):continue
                emit(a,b,key,values(groups[a],key),values(groups[b],key))
        for a,b in shared:
            keys=[k+"-"+seed for k in (a,b) for seed in ("811","2718")]
            if not all(k in groups for k in keys):continue
            for metric in main+(("late_lag1_psnr","late_all_psnr") if a.startswith("dual-") else ()):
                u,v,x,y=[values(groups[k],metric) for k in keys]
                emit(a,b,metric,(u+v)/2,(x+y)/2)
        for arm,g in groups.items():
            if arm.startswith(("dual-","matched-")):
                emit(arm,"carry","prediction_mse",values(g,"prediction_mse"),values(g,"carry_mse"))
                emit(arm,"carry","prediction_measured_mse",values(g,"prediction_measured_mse"),values(g,"carry_measured_mse"))
                emit(arm,"now","late_lag1_psnr",values(g,"late_lag1_psnr"),values(g,"lag1_psnr"))
            if arm.startswith("feedback-"):
                for key in ("0","1","2","34","5"):
                    count=values(g,"n"+key)
                    before=values(g,"before"+key)
                    after=values(g,"after"+key)
                    if not count.sum():continue
                    delta=(after-before).sum()/count.sum()
                    lo,hi=np.quantile((boot@(after-before))/(boot@count),[.025,.975])
                    w.writerow([split,arm,"instant","distance"+key,int(count.sum()),
                        after.sum()/count.sum(),delta,lo,hi,int((after<before).sum())])
            if arm.startswith("action-"):
                emit(arm,"score","common_free_mae",values(g,"common_free_mae"),values(g,"score_free_mae"))
            if "/" in arm:
                for field in ("shared_psnr","all_psnr","warm_psnr","warm_ssim","warm_unobserved_mae",
                              "lag1_psnr","zero_pixels","cold_mismatch","wall_s","steady_ms","first_ms"):
                    if all(v.get(field) for v in g):w.writerow([split,arm,"-",field,n,values(g,field).mean()])


def packed(root,ids):
    import gzip
    import base64
    import contextlib
    import io
    rows=io.StringIO()
    with contextlib.redirect_stdout(rows):
        summarize_pairs(root,ids)
    print(base64.b64encode(gzip.compress(rows.getvalue().encode("utf8"),mtime=0)).decode("ascii"))


def main(root,ids):
    if ids[0]=="pairs":return packed(root,ids[1:])
    out=csv.writer(sys.stdout,lineterminator="\n")
    out.writerow("job split arm n frames epoch stop psnr ssim free_mae temporal warm lag1 common tail first next8 steady_ms serial_ms correction_ms cold_total_ms archive_sha".split())
    for token in ids:
        job=int(token)
        found=list(root.glob(f"flow-student-belief-rb-*-{job}"))
        if not found:continue
        d,=found
        if not (d/"complete.json").exists():continue
        if "choose-labels-" not in d.name:
            out.writerows(summarize(d))


if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2:])
