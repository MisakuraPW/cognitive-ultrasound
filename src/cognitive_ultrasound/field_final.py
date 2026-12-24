"""Independent blind three-way lock followed by an audit of existing test receipts."""
import csv
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .field_choice import benchmark, rank
from .field_data import cohort, log, sha
from .field_mechanism import write_json, write_rows
from .field_release import decision, verify_source, read
from .field_response import prepare_net
from .field_train import configure

ARMS = ("Astar", "B", "C")
FIELDS = ("all_psnr", "all_ssim", "all_mae", "all_unobserved_mae",
          "common_mae", "common_unobserved_mae")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def mask_stats(bits, n):
    m = np.unpackbits(np.frombuffer(bytes.fromhex(bits), dtype=np.uint8)).reshape(n,112).astype(bool)
    require((m.sum(1)==14).all() and np.array_equal(np.flatnonzero(m[0]),np.arange(0,112,8)), "budget")
    ix = np.where(m[1:])[1].reshape(-1,14)
    return dict(covered=int(m.any(0).sum()), overlap=float((m[1:] & m[:-1]).sum(1).mean()),
                min_gap=float(np.diff(ix,axis=1).min(1).mean()))


def receipt(path, src, lengths):
    end=read(path,"complete.json")
    t=read(path,"test.json")
    require(end["signature"]==src["signature"] and end["chosen"]==src["locked"]==t["checkpoint"]
            and sha(path/"test.json")==end["test_sha256"] and sha(path/"test-cases.csv")==t["case_sha256"]
            and t["cases"]==len(lengths)==500 and t["frames"]==sum(lengths)
            and t["budget"]==14 and t["projection"]==0 and t["timing"]=="sparse-stream-v1"
            and t["signature"]=="/".join([src["signature"],src["locked"]["sha256"],t["online"],t["device"]]),
            "unmatched test receipt")
    with (path/"test-cases.csv").open() as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==1000,"case count")
    by_mode={k:[] for k in ("now","late")}
    coverage=[]
    for i,n in enumerate(lengths):
        r=read(path/"test-cases",f"{i:04d}.json")
        require(r["signature"]==t["signature"],"test case provenance")
        coverage.append(mask_stats(r["mask_bits"],n))
        for j,key in enumerate(by_mode):
            row=rows[2*i+j]
            require(int(row["case"])==i and row["mode"]==key and int(row["frames"])==n
                    and int(row["lines"])==14 and float(row["projection"])==0,"case coverage")
            by_mode[key].append({k:float(row[k]) for k in FIELDS})
    for mode,items in by_mode.items():
        for k in FIELDS[:4]:
            require(np.isclose(t["metrics"][mode][k],np.mean([v[k] for v in items])),"test mismatch")
        for k in ("cold_ms","first_warm_ms","decision_ms","steady_ms","fps"):
            require(t["metrics"][mode][k]>0,"test timing")
    t["coverage"]={k:float(np.mean([r[k] for r in coverage])) for k in coverage[0]}
    return t,by_mode,coverage


def contrasts(out,cases):
    rng=np.random.default_rng(811)
    boot=rng.integers(0,500,(3000,500))
    rows=[]
    summary=[]
    for left,right in itertools.combinations(ARMS,2):
        for mode in ("now","late"):
            diff=np.array([[b[k]-a[k] for k in FIELDS] for a,b in
                zip(cases[left][mode],cases[right][mode],strict=True)])
            require(diff.shape==(500,len(FIELDS)) and np.isfinite(diff).all(),"paired outcomes")
            label=dict(delta=right+"-"+left,mode=mode)
            rows.extend(dict(**label,case=i,**dict(zip(FIELDS,v))) for i,v in enumerate(diff))
            for key,v in zip(FIELDS,diff.T):
                lo,hi=np.quantile(v[boot].mean(1),[.025,.975])
                summary.append(dict(**label,metric=key,mean=float(v.mean()),lo=float(lo),hi=float(hi),
                                    positive=int((v>0).sum())))
    write_rows(out/"test-deltas.csv",rows)
    write_rows(out/"paired.csv",summary)
    return summary


@torch.no_grad()
def main(out,data):
    start=time.monotonic()
    root=out.parent
    field=root.parent/"field"
    selected=decision(field/"choice-s811-2077551")
    mode,source,fold=selected
    paths=dict(Astar=field/source["folder"],B=root/"risk-fresh-s811-2077537",C=root/"gain-fresh-s811-2077545")
    verify_source(paths["Astar"],selected)
    device=configure(811)
    names,ns,index=cohort(out,data)
    require(index==fold and len(ns["val"])==500,"fold")
    nets,src={},{}
    warm=read(root/"warm-fresh-s811-2077537","complete.json")
    for k,p in paths.items():
        cfg=read(p,"protocol.json")
        net,sig,locked=prepare_net(p,index,device)
        require(cfg["seed"]==811 and cfg["mode"]==(mode if k=="Astar" else "fresh")
                and (cfg["cold"],cfg["warm"],cfg["particles"])==(4,2,4)
                and cfg["revision"]==(p/"revision.txt").read_text().strip()
                and cfg["frames"]=={s:sum(v) for s,v in ns.items()}
                and cfg["videos"]=={s:len(v) for s,v in ns.items()}
                and all(torch.isfinite(v).all().item() for v in net.parameters()),"protocol")
        if k!="Astar":
            require(cfg["arm"]=={"B":"risk","C":"gain"}[k] and cfg["shared"]==warm
                    and warm["epoch"]==3 and 4<=locked["epoch"]<=24,"stage")
        nets[k]=net
        src[k]=dict(weights=str(p/"best.pt"),signature=sig,locked=locked,protocol=cfg)
    per,cases,reg,stamp=benchmark(out,data,device,names,ns,index,nets,src,start)
    vote=rank(per,variants=ARMS)
    winner=vote["winner"]["variant"]
    write_rows(out/"validation.csv",per)
    write_rows(out/"validation-cases.csv",[dict(case=i,arm=k,**r[k]) for i,r in enumerate(cases) for k in ARMS])
    lock=dict(stamp=stamp,registered=reg,values=per,**vote)
    write_json(out/"locked.json",lock)
    log("FINAL_LOCK",winner=winner)
    # Only after the immutable validation choice, open existing test outputs.
    tests,records,coverage={},{},[]
    for k,p in paths.items():
        tests[k],records[k],stats=receipt(p,src[k],ns["test"])
        coverage.extend(dict(arm=k,case=i,**v) for i,v in enumerate(stats))
    write_rows(out/"coverage.csv",coverage)
    paired=contrasts(out,records)
    gaps={}
    for label,refs in (("restricted_no_teacher",(27.6039,28.6350)),("old_distilled",(27.7198,28.7948))):
        delta={m:tests[winner]["metrics"][m]["all_psnr"]-ref for m,ref in zip(("now","late"),refs)}
        gaps[label]=dict(candidate_minus_historical_db=delta,below={m:v<0 for m,v in delta.items()})
    second=[]
    for p in field.glob("*-2077563/complete.json"):
        cfg=read(p.parent,"protocol.json")
        if cfg["mode"]==mode and cfg["seed"]==1927 and cfg["index"]==index:
            second.append(str(p))
    card=dict(status="validation_selected_candidate_only",arm=winner,selected=src[winner],
              architecture_Astar=mode,teacher=False,choice_job=2077551,job=os.environ["SLURM_JOB_ID"],
              revision=reg["revision"],validation_same_card=per,lock_sha256=sha(out/"locked.json"),
              test_by_arm=tests,test_timing="separate receipts only; compare validation timings",
              second_seed=dict(job=2077563,applies_only_to="Astar",completed_receipts=second,
                  selected_has_second_seed=winner=="Astar" and bool(second)),
              historical_context_only=gaps,paired_test=paired)
    write_json(out/"candidate.json",card)
    write_json(out/"complete.json",dict(winner=winner,sha256=sha(out/"candidate.json"),
               job=card["job"],seconds=time.monotonic()-start))
    log("FINAL_DONE",winner=winner)


if __name__=="__main__":
    with torch.cuda.stream(torch.cuda.Stream(device="cuda:0")):
        main(Path(sys.argv[1]),Path(sys.argv[2]))
