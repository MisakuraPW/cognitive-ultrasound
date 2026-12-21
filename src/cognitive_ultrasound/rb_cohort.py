"""Frozen uncut validation cohort, shared between Torch and JAX processes."""
import numpy as np
from .rb_fullbank import inputs,record,checked,read_json,SHA,WEIGHT,digest,sha256
from .rb_confirm import PREFIX
from .recon_bank import read,bind,atomic_json
from .fusion_bench import shared_info
from .predict_report import report_bundle,table

BANK=2017729
MEMORY=2017792
SEAL=dict(lock="ba3864b0655bfe9c7a63ace0a5810f162a8b8442d9455401e90ba5e94fd2e0ab",
          index="9250180a79ef6ebe6e91f17d32d42a97e798da6d04a2702e03bbca9cab8e12f3")
READER="7962f0c12602c4ef3b7eadb53f1ca0bb4ac078b677b665c085108ae651af6708"


class Cohort:
    def __init__(self,out,data):
        self.data=data
        self.parent=out.parent/f"{PREFIX}membank-{BANK}"
        self.meta,self.idx,seal=checked(self.parent)
        self.prior,self.names,_,self.base,_,train,extra=inputs(out,data)
        self.shared,self.info=shared_info(out,data)
        self.more=read_json(self.prior[2]/"model_run.json")
        if (seal!=SEAL or self.meta["names"]!=self.names or self.meta["seal"]!=train
            or self.meta["extra"]!=extra or self.meta["score"]!=SHA or self.meta["f0"]!=WEIGHT
            or self.more["source"]!=digest(self.info) or len(self.idx["eval"])!=400
            or sum(r["frames"] for r in self.idx["eval"])!=67996):
            raise ValueError("wrong shared measurements")

    def case(self,i,part="eval"):
        return record(self.parent,self.prior,self.meta,self.idx,self.data,part,i)

    def cold(self,i,a):
        n=self.names["eval"][i]
        p,info=(self.shared,self.info) if i<96 else (self.prior[2],self.more)
        x,cold,key=read(p,self.data,n,info)
        np.testing.assert_array_equal(x[...,0],a["label"][:len(x)])
        np.testing.assert_array_equal(cold["mask"],a["mask"][0])
        np.testing.assert_array_equal(cold["measurement"][...,0],a["y"][0])
        return cold,key


def lock_run(out,**params):
    run=dict(revision=(out/"revision.txt").read_text().strip(),bank=BANK,trajectory=SEAL,
             score=SHA,f0=WEIGHT,card="NVIDIA RTX A6000",precision="FP32",**params)
    bind(out,run)
    return digest(run)


def finish(out,rows,arms,elapsed,extra=()):
    for arm in arms:
        a=[r for r in rows if r["arm"]==arm]
        for group,n,w in [("full",400,67596),("head",400,25183),("post64",397,42413),("last16",400,6400)]:
            v=[r for r in a if r["segment"]==group]
            if (len(v)!=n or len({r["case"] for r in v})!=n or sum(r["warm"] for r in v)!=w or
                any(r["actual_lines"]!=14 or r["observed_max_error"]!=0 for r in v)):
                raise ValueError((arm,group,"coverage or projection"))
    table(out/"cases.csv",rows)
    atomic_json(out/"run.json",dict(elapsed_s=elapsed,arms=list(arms),frames=67996,warm=67596))
    report_bundle(out,["model_run.json","run.json","cases.csv","device.json",*extra])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("FULL_OK",arms,len(rows),flush=True)
