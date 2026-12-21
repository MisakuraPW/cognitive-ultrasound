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


def main(root,ids):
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
