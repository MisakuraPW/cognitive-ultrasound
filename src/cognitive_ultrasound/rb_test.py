"""One job per new fit. Evaluate the seven already frozen controls together, without retraining."""
import sys
from time import perf_counter as clock
from pathlib import Path
import numpy as np
import torch
from .rb_testbank import (history,frozen,evaluate,frames_for,raw,unpack,artifact,bind,table,
    atomic_json,read_json,sha256,digest,configure,environment,PREFIX,REFERENCE,WEIGHT,SHA,SEAL,
    READER,Reader,load,report_bundle,fingerprint)
from .rb_cohort import Cohort
from .rb_memory import training,checked,fit,TAIL,infer,data_for
from .student_casl import saved_cold
from .student_protocol import archive_arrays

JOB=2026924
LOCKED={
 ("bwmem",811):(2017789,"ece1475496508a9ca0bbb2d866112dc1eefc180b2d11664ad17cc041ab5c832e"),
 ("bmum",811):(2017790,"69bd5ac34c6f10bfed485182d8ce19fc8484970e5198bb2d272d84eef6cd4837"),
 ("bupmem",811):(2017791,"4f645b556f1a74e649d872b240dcfce51732c57e6b98a9e1de0bbade9c323f6e"),
 ("bwmem",2718):(2017794,"310e2d6d7a1ca5563a75475240c59e1baef2b91e50ef5fada636d023a7fa44a6"),
 ("bmum",2718):(2017795,"cb8b2604e391f850ee5b8817f685392bdfc304d36261bc1bab4a55f5a5d4cb7e"),
 ("bupmem",2718):(2017796,"7d32540c49761037d1a784e3d027a7da0ece1f4e5269ae2a2f24094b3df8f9ac"),
 ("bfmem",2718):(2017797,"49fbc23ab4059d7b3eeda6dbc6161c6771de6375eab03c6bd8d540cea287bbae")}
PLANS={811:"2da41a3053f7f69548bcd81d02654ccbb34cff5bd6238971f83f4b031c127c0c",
       2718:"125078dee25cae73899ddd2049718a41b2a9d7a2137f6340c463eacd7f1ca995"}
PRE={
 "b1":(2016902,"a1c3e24b3da2e1ec8e30a09b28e65341186f29a723c0c8ee5f7e94460604823d","71e81e6aa0409020aac7753511a20e7a05f1b6bc0e6a4b53c387737dc59d6a61"),
 "b2":(2016903,"f678c05e39e8fe522d372ca0779179e9599b5af0ad760ae8336957eaea38251a","e4bbfb58672833c096fc236794f464093bda1a6b4d931d14712a71d0b241cbd0"),
 "b2i":(2016904,"7bccde0e6aae19ef022dfc29171d55b4962ab65fcd15dfccfebbfaaca7e84765","7d9e64dc416b5c9eaab6feb5bcd5d27446faf96c7725f6efa2def4e7fad19f2c"),
 "b2d":(2016905,"82b4f49c1b0a0931e5529228078ef2f67405caeb90599e4d2a34adcde25db985","a171746340ba10fe523be09c8c42b5118e892a1536268ef732dafaf8c41ce50a"),
 "b2u":(2016906,"46d342dd93ec5e8cc76739c241345229b256594ba88b497c59a9b0a9cc2eca1f","83bc71796527376b9a1e8f1c8c602056918a88bf9c467effea91173c8211fbaf")}


class TestBank:
    def __init__(self,out,data):
        self.data=data
        _,self.teacher,_,self.c,self.names,_=history(out,data)
        p=self.p=out.parent/f"{PREFIX}testbank-{JOB}"
        meta=read_json(p/"model_run.json")
        self.idx=read_json(p/"index.json")
        self.seal=read_json(p/"complete.json")
        self.run=read_json(p/"run.json")
        if (any(sha256(p/k)!=h for k,h in self.seal["members"].items()) or
            self.run["index"]!=digest(self.idx) or len(self.idx)!=500 or self.run["matches1978859"]!=500
            or meta["cases"]!=digest(self.names) or meta["reference"]!=REFERENCE or meta["reader"]!=READER
            or meta["f0"]!=WEIGHT or meta["score"]!=SHA):
            raise ValueError("wrong test trajectory")

    def case(self,i):
        n=self.names[i]
        path=self.p/"states"/f"{i:03}.npz"
        row=self.idx[i]
        if sha256(path)!=row["sha256"] or fingerprint(self.data/"test"/n)!=self.c["files"][n]["file"]:
            raise ValueError("test provenance")
        x=frames_for(self.data,"test",n)[...,0]
        a=unpack(x,archive_arrays(path))
        cold=saved_cold(artifact(self.teacher,"teacher","test",n))
        if (len(x)!=self.c["files"][n]["count"] or raw(cold["prediction"][...,0])!=row["cold"]
            or raw(a["mask"])!=row["mask"] or raw(a["z"])!=row["fm"]):
            raise ValueError("state provenance")
        return a,cold


def fitting(out,data,device,lock,task):
    if task=="locked":
        bind(out,lock)
        return {key:frozen(out,*key,*item) for key,item in LOCKED.items()}
    arm,seed=task.split("-")
    seed=int(seed)
    if arm not in (*PRE,"bs","bset") or seed not in PLANS:raise ValueError(task)
    group=Cohort(out,data)
    tail=out.parent/f"{PREFIX}tail-{TAIL}"
    source,records,receipt=checked(tail)
    if (source["seal"]!=group.meta["seal"] or source["cap"]!=64 or len(records)!=1024 or
        len(group.idx["dev"])!=100 or group.meta["dev_cap"]!=64):raise ValueError("dev100")
    torch.manual_seed(seed)
    net=Reader(arm).to(device)
    lock.update(arm=arm,seed=seed,seal=source["seal"],extension=receipt,extra=group.meta["extra"],
        epochs=72,first=24,patience=8,delta=.01,clip=8,batch=4,clips_per_case=2,
        selection="100 development videos warm PSNR",params=sum(p.numel() for p in net.parameters()))
    bind(out,lock)
    if not (out/"selected.json").exists():
        train=training(group.prior,tail,source,records)
        dev=[data_for(group.case(i,"dev")) for i in range(100)]
        fit(out,net,lock,device,train,dev,starts=PRE)
    sel=read_json(out/"selected.json")
    if sel["signature"]!=digest(lock):raise ValueError("selection")
    return {(arm,seed):(out/sel["file"],sel)}


def scores(out,bank,models,device,identity):
    rows=[]
    for i in range(500):
        p=out/"cases"/f"{i:03}.json"
        sig=digest([identity,bank.idx[i]])
        if not p.exists():
            a,cold=bank.case(i)
            frame=data_for(a)
            q=[]
            for (arm,seed),net in models.items():
                y,t=infer(net,frame,device,i,timing=True)
                q.append(dict(case=i,arm=arm,seed=seed,mask=bank.idx[i]["mask"],
                    first_warm_ms=1e3*t[1,0],steady_ms=1e3*t[2:,0].mean(),
                    p95_ms=1e3*np.quantile(t[2:,0],.95),warm_readout_s=t[1:,0].sum(),
                    **evaluate(a["label"],y[:,0],a["mask"],cold["prediction"][...,0])))
            atomic_json(p,dict(signature=sig,rows=q))
        val=read_json(p)
        if val["signature"]!=sig:raise ValueError("resume")
        rows.extend(val["rows"])
        if i<2 or (i+1)%25==0:print("TEST",i+1,flush=True)
    for arm,seed in models:
        group=[r for r in rows if (r["arm"],r["seed"])==(arm,seed)]
        if ([r["case"] for r in group]!=list(range(500)) or sum(r["frames"] for r in group)!=88167
            or any(r["projection"] or r["lines"]!=14 for r in group)):raise ValueError("coverage")
    return rows


def main(out,data,task):
    start=clock()
    device=configure(False,3)
    if torch.cuda.get_device_name()!="NVIDIA RTX A6000":raise ValueError("card")
    atomic_json(out/"device.json",environment(device))
    lock=dict(revision=(out/"revision.txt").read_text().strip(),task=task,test_bank=JOB,
              cohort=SEAL,f0=WEIGHT,score=SHA,precision="FP32")
    result=fitting(out,data,device,lock,task)
    models,weights={},[]
    for key,(p,sel) in result.items():
        if sel["plans"]!=PLANS[key[1]] or sha256(p)!=sel["sha"]:raise ValueError("weight or sampling plan")
        net=Reader(key[0]).to(device)
        net.load_state_dict(load(p))
        models[key]=net.eval().requires_grad_(False)
        weights.append(dict(arm=key[0],seed=key[1],sha=sel["sha"],epoch=sel["epoch"]))
    bank=TestBank(out,data)
    t=clock()
    rows=scores(out,bank,models,device,digest([lock,weights,bank.run["index"]]))
    table(out/"cases.csv",rows)
    atomic_json(out/"run.json",dict(weights=weights,wall_s=clock()-start,test_s=clock()-t,
                                   source=bank.run["index"],peak=torch.cuda.max_memory_allocated()))
    more=[] if task=="locked" else ["selected.json","curve.csv","dev100.csv"]
    report_bundle(out,["model_run.json","cases.csv","run.json","device.json",*more])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("TEST_OK",task,len(rows),flush=True)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
