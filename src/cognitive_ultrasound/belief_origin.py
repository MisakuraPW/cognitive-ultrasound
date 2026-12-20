"""Natural teacher and paired interventions. Never use X as a regressor."""
import csv,sys
from pathlib import Path
import numpy as np
from .belief_equation import (matrices,gain,TEACHER,FIT,OLD,kernels,fields,frames_for,
                              verified_teacher,read_case,sha256,atomic_json,digest,read_json,
                              interval,table,report_bundle)
from .polar import cached_cartesian_to_polar_matrix
from .student_protocol import committed
from .preparation.common import atomic_npz

BANDS=(slice(0,37),slice(37,74),slice(74,112))
def plans(mask,innovation,ops):
    idx=np.stack([np.flatnonzero(m) for m in mask])
    y=np.take_along_axis(innovation,idx[:,None],axis=2)
    d=abs(idx[:,:,None]-np.arange(112)).min(1)
    return d,{key:y@np.stack([gain(ops[key],j,key=="joint") for j in idx])
              for key in ("k9","joint")}

def cosine(a,b):
    return (a*b).sum()/max(1e-25,np.sqrt((a*a).sum()*(b*b).sum()))

def spatial(x,tag):
    return {tag+str(k):float(cosine(x[...,k:],x[...,:-k])) for k in (1,2,4,8)}

def geometry():
    rng=np.random.default_rng(4071)
    noise=np.stack([cached_cartesian_to_polar_matrix(rng.normal(size=(112,112)),interpolation="cubic")
                    for _ in range(48)])
    return [dict(depth=i,**spatial(noise[:,s],"white")) for i,s in enumerate(BANDS)]

def natural(a,x,ops,coef=None):
    m=fields(a)["mean"].astype(float)
    mask=a["mask"]
    if not np.array_equal(x.swapaxes(1,2)[mask].reshape(len(x),14,112),a["measurements"]):
        raise ValueError("wrong evidence")
    old=m[:-1]
    delta=np.diff(m,axis=0)
    d,est=plans(mask[1:],x[1:]-old,ops)
    j=est["joint"]
    lag=np.zeros_like(delta)
    lag[1:]=delta[:-1]
    lap=np.pad(old,((0,0),(0,0),(1,1)),mode="edge")
    lap=lap[...,2:]+lap[...,:-2]-2*old
    # Last observed residual history, prior spatial curvature and instantaneous correction.
    design=np.stack([j,lag,lap,old,np.ones_like(j),j*abs(j)],axis=-1)
    if coef is None:
        a=design.reshape(-1,6)
        return np.column_stack([a.T@a,a.T@(delta-j).ravel()])
    est["past_new"]=j+design@coef
    corr=[]
    for i,s in enumerate(BANDS):
        sample=x[:,s].astype(float)
        corr.append(dict(depth=i,**spatial(sample-sample.mean(0),"centered"),
            **spatial(np.diff(sample,axis=0),"motion"),**spatial(sample[1:]-old[:,s],"innovation"),
            **spatial(delta[:,s],"teacher")))
    return summarize(d,delta[:,None],est),corr

def summarize(d,signals,est):
    rows=[]
    for i,s in enumerate((*BANDS,slice(None))):
        vals=signals[:,:,s].transpose(0,3,1,2)
        for dist in (-2,-1,0,1,2,3,4):
            region=d>=0 if dist==-2 else d>0 if dist==-1 else np.minimum(d,4)==dist
            if not region.any():
                continue
            t=vals[region]
            power=np.mean(t*t)
            row=dict(depth=i,distance=dist,n=int(region.sum()),energy=power)
            if t.shape[1]==2:
                row["between_seed"]=np.mean(t[:,0]*t[:,1])
                row["seed_cos"]=cosine(t[:,0],t[:,1])
            for name,y in est.items():
                pred=y[:,s].transpose(0,2,1)[region][:,None]
                err=t-pred
                row[name+"_skill"]=1-np.mean(err**2)/max(power,1e-25)
                row[name+"_mse"]=np.mean(err**2)
                if t.shape[1]==2:
                    row[name+"_residual_cross"]=np.mean(err[:,0]*err[:,1])
            rows.append(row)
    return rows

def interventions(root,ops):
    rows=[]
    with (root/"receipts.csv").open(encoding="utf-8-sig") as f:
        refs={r["sha"]:int(r["case"]) for r in csv.DictReader(f)}
    for path in sorted((root/"branches").glob("*.npz")):
        index=refs.pop(sha256(path))
        if not committed(path):
            raise ValueError("branch receipt")
        with np.load(path) as z:
            m=z["prior"].astype(float)
            d,est=plans(z["mask"],z["y"][:,2]-m,ops)
            f=z["f"].astype(float)
            for label,target in (("step",f[:,:,2]-m[:,None]),("response",f[:,:,2]-f[:,:,0])):
                for r in summarize(d,target,est):
                    rows.append(dict(case=index,signal=label,**r))
    if refs or len(set(r["case"] for r in rows))!=32:
        raise ValueError("missing intervention")
    return rows

def main(out,data):
    teacher=out.parent/"flow-student-1024-teacher-1937651"
    source=out.parent/"flow-student-belief-response-1976551"
    c=verified_teacher(teacher)
    kernel=out.parent/OLD/"fit.npz"
    if digest(c)!=TEACHER or sha256(kernel)!=FIT:
        raise ValueError("identity")
    with np.load(kernel) as w:
        ops,meta=matrices(kernels(w["g"],w["v"])["k9"])
    names=c["groups"]["train"]
    def inputs(n):
        return read_case(teacher,c,data,"train",n),frames_for(data,"train",n)[...,0],ops
    h=np.zeros((6,7))
    for i,n in enumerate(names[:64]):
        file=out/"cases"/f"normal{i}.npz"
        if not file.exists():
            atomic_npz(file,h=natural(*inputs(n)))
        with np.load(file) as z:
            h+=z["h"]
    coef=np.linalg.solve(h[:,:6],h[:,6])
    atomic_json(out/"source.json",dict(revision=out.name,teacher=TEACHER,fit=FIT,
        responses=sha256(source/"receipts.csv"),fit64=digest(names[:64]),held128=digest(names[-128:]),
        residual=coef.tolist(),**meta))
    table(out/"geometry.csv",geometry())
    branches=interventions(source,ops)
    table(out/"branches.csv",branches)
    print("BRANCHES",len(branches),flush=True)
    rows,space=[],[]
    for i,n in enumerate(names[-128:],897):
        f=out/"cases"/f"{i}.json"
        if not f.exists():
            atomic_json(f,natural(*inputs(n),coef))
        r,s=read_json(f)
        rows.extend(dict(case=i,signal="natural",**v) for v in r)
        space.extend(dict(case=i,**v) for v in s)
        if not i%8: print("NATURAL",i,flush=True)
    table(out/"natural.csv",rows)
    table(out/"space.csv",space)
    summary={}
    for key in ("natural","step","response"):
        for distance in (-2,-1,0,1,2,3,4):
            group=[r for r in rows+branches if r["depth"]==3 and r["signal"]==key and r["distance"]==distance]
            if group:
                summary[key+str(distance)]={k:interval([r[k] for r in group]) for k in group[0]
                    if k not in ("case","signal","depth","distance","n")}
    atomic_json(out/"summary.json",summary)
    report_bundle(out,["source.json","summary.json","natural.csv","space.csv","geometry.csv","branches.csv"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("ORIGIN_OK",len(space),flush=True)

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
