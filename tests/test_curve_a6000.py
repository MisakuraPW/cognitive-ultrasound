import hashlib
import numpy as np
import pytest
from cognitive_ultrasound import phase3_testcurve as t, curve_join as j
from test_phase3_curve import fixture, Dummy


def test_card_identity():
    t.check_device(dict(gpu="NVIDIA RTX A6000",precision="highest"),"A6000")
    for gpu,precision in [("NVIDIA L20","highest"),("NVIDIA RTX A6000","default"),
                          ("NVIDIA RTX 6000 Ada Generation","highest")]:
        with pytest.raises(ValueError):t.check_device(dict(gpu=gpu,precision=precision),"A6000")
    x,cold=fixture()
    r=t.c.run_case(Dummy(),x,cold,extra_reads=True)
    q=t.enrich(1,50,50,r,cold,len(x),np.zeros(5),"A6000")
    assert "cold_a6000_s" in q and "cold_l20_s" not in q


def test_join_device_and_coverage(tmp_path,monkeypatch):
    # Synthetic 500-video metadata, exact frame totals. Mock only heavy per-window arrays.
    lengths=[176]*333+[177]*167
    ids=list(range(6))
    out=tmp_path/"combined"
    out.mkdir()
    (out/"revision.txt").write_text("test")
    protocol=dict(lengths=lengths,source=t.MANIFEST,split="test",cap=None,budget=14,
        device=t.DEVICES["A6000"],cold="500 fresh A6000 per video",precision="FP32",
        particles=2,window=3,acquisition="autonomous",
        schedule=[dict(steps=k,dps=g,indices=t.c.guidance_indices(k,g).tolist()) for k,g in t.c.ARMS])
    for b,cases in enumerate(t.split(lengths)):
        p=tmp_path/f"phase3-testcurve-a6000-{b}-{b}"
        p.mkdir()
        t.atomic_json(p/"protocol.json",protocol)
        t.atomic_json(p/"device.json",dict(gpu=t.DEVICES["A6000"],precision="highest"))
        t.atomic_json(p/"run.json",dict(part=b,protocol=t.digest(protocol)))
        rows=[]
        for i in cases:
            for k,g in t.c.ARMS:
                n=lengths[i]
                row=dict(case=i,shard=b,steps=k,dps=g,frames=n,warm=n-1,common=n-3,
                         lines=14,first_case=int(i==cases[0]),ms=k+.2*g,first_ms=101,cold_a6000_s=1.)
                for r in (*t.c.READS,"all","lag2"):
                    for key in t.c.KEYS:row[r+"_"+key]=i*.001+.01*k+.0005*g
                rows.append(row)
        t.c.table(p/"cases.csv",rows)
        t.c.report_bundle(p,["cases.csv","device.json","protocol.json","run.json"])
        t.atomic_json(p/"complete.json",t.read_json(p/"analysis_receipt.json"))
    old=j.read_json
    monkeypatch.setattr(j,"read_json",lambda p:dict(sha256="dummy") if p.name.startswith("s") and p.name.endswith(".json") and "cases" in p.parts else old(p))
    monkeypatch.setattr(j,"sha256",lambda p:"dummy" if p.suffix==".npz" else t.sha256(p))
    original=np.load
    class Timing(dict):
        def __enter__(self):return self
        def __exit__(self,*args):pass
    def mock(p,*args,**kwargs):
        if str(p).endswith(".npz"):
            return Timing(timing=np.ones((lengths[int(p.parent.name)]-1,2))*.01)
        return original(p,*args,**kwargs)
    monkeypatch.setattr(np,"load",mock)
    j.main(out,ids,"A6000")
    assert len((out/"cases.csv").read_text().splitlines())==5501
    assert len((out/"pareto.csv").read_text().splitlines())==34
    rec=t.read_json(out/"chunks.json")
    data=(out/rec["file"]).read_bytes()
    assert rec["sha256"]==hashlib.sha256(data).hexdigest()
    assert rec["hashes"]==[hashlib.sha256(data[i:i+17640]).hexdigest() for i in range(0,len(data),17640)]
    assert t.DEVICES["A6000"] in (out/"pareto.svg").read_text(encoding="utf8")
    with pytest.raises(ValueError):j.main(out,[1]*6,"A6000")
