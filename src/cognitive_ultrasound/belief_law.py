"""Permutation-invariant evolution of empirical belief. Archive-only CPU study."""
import sys,csv
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .belief_spread import (verified_teacher,TEACHER,digest,RECEIPTS,committed,
    read_case,sha256,atomic_json,read_json,table,report_bundle,sample_case)
from .predict_report import interval

LAGS=(1,2,3,4,6,8,12)
REGIONS=("measured","near","mid","far")
ARCH="fc461ff0ca1eb4725cadb1abe50e3e0e4355365e7144105f07123a31fb42b954"


def distance(mask):
    t,j=np.where(mask)
    if not (mask.sum(1)==14).all(): raise ValueError("budget")
    return abs(j.reshape(-1,14,1)-np.arange(112)).min(1)

def local(x):
    x=np.pad(x,((0,0),(1,1)),mode="edge")
    return .5*(x[:,2:]+x[:,:-2])

def region(d):
    return [d==0,d==1,(d>=2)&(d<=3),d>=4]

def cosine(a,b):
    x,y=a.ravel().astype(float),b.ravel().astype(float)
    return float((x@y)/max(np.linalg.norm(x)*np.linalg.norm(y),1.e-20))

def geometry(z):
    # Signed cross-column covariance averaged across matched depth positions.
    v=z.astype(np.float32)-z.mean(1,keepdims=True)
    g=v.reshape(len(v),-1,112)
    c=g.transpose(0,2,1)@g/g.shape[1]
    sd=np.sqrt(np.maximum(np.diagonal(c,axis1=1,axis2=2),0))
    ii=np.arange(112)
    c[:,ii,ii]=0
    return sd,c

def features(m,y,mask,d,sd,c):
    prev=sd[:-1]
    mean=m[:-1].mean(1)
    r=(y-m[:-1])*mask[:,None]
    amp=np.sqrt(np.mean(r*r,1))
    length=np.linalg.norm(c[:-1],axis=2)
    joint=np.linalg.norm(c[:-1]*mask[:,None],axis=2)
    # Column RMS prediction. No future labels or post-update samples in features.
    return np.stack([np.ones_like(prev),prev,local(prev),abs(mean-local(mean)),
        length,*(w.astype(float) for w in region(d)[:3]),prev*mask,prev*(d==1),
        prev*((d==2)|(d==3)),joint,amp,local(amp),local(local(amp)),local(local(local(amp)))],-1)

def gram(x,target):
    v=np.column_stack((x.reshape(-1,x.shape[-1]),target.ravel()))
    return v.T@v/len(v)

def fit(stat):
    out={}
    for name,n in (("prior",5),("mask",12),("innovation",16)):
        g=stat[:n,:n]
        out[name]=np.linalg.solve(g+1e-4*np.diag(np.maximum(np.diag(g),1e-9)),stat[:n,-1])
    return out

def temporal(m,sd,c,q):
    def centered(x):return x-x.mean(0)
    objs=[centered(x) for x in (m,sd,c,q)]
    return [dict(lag=k,**{name:cosine(x[:-k],x[k:]) for name,x in zip(
        ("mean","rms","offdiag","score"),objs)}) for k in LAGS if len(m)>k]

def events(mask,d,sd,q,c):
    out=[]
    gap=np.linalg.norm(c,axis=2)
    for name,reg in zip(REGIONS,region(d)):
        for lag in (0,1,2,3,4,6,8):
            n=len(mask)-lag
            if n<=0:continue
            keep=reg[:n].copy()
            # Conditional recovery since the anchor, censor new local exposures.
            for j in range(1,lag+1):
                keep &= d[j:j+n]>1
            if not keep.any():continue
            t,k=np.where(keep)
            row=dict(group=name,lag=lag,count=len(t))
            for key,x in (("sd",sd),("q",q),("joint",gap)):
                row[key+"_before"]=x[t,k].mean()
                row[key+"_after"]=x[t+1+lag,k].mean()
                row[key+"_initial"]=x[t+1,k].mean()
            out.append(row)
    return out

def case(task):
    out,root,c,data,i,coef=task
    path=out/"cases"/f"{i:04}.json"
    if path.exists():return read_json(path)
    a=read_case(root,c,data,"train",c["groups"]["train"][i])
    m,y,mask=sample_case(a)
    sd,off=geometry(a["posterior"])
    q=a["raw_scores"].astype(float)
    d=distance(mask)
    x=features(m,y,mask,d,sd,off)
    target=np.diff(sd.astype(float),axis=0)
    result=dict(frames=len(m))
    if coef is None:
        result.update(stat=gram(x,target))
    else:
        pred={name:x[...,:len(b)]@b for name,b in coef.items()}
        result.update(time=temporal(m,sd,off,q),events=events(mask,d,sd,q,off),skill=[])
        for name,g in zip(("all",*REGIONS),[np.ones_like(d,bool),*region(d)]):
            v=target[g]
            if not len(v):continue
            result["skill"].append(dict(group=name,delta=v.mean(),shrink=(v<0).mean(),
                **{k:1-np.mean((v-u[g])**2)/max(np.mean(v*v),1e-20) for k,u in pred.items()}))
    atomic_json(path,result)
    return result

def matched(i,z):
    # Intervention contains unsigned marginal spread only. Never infer signed covariance.
    prior=z["resume_posterior_samples"][...,-1]
    np.testing.assert_array_equal(prior.mean(1),z["prior"])
    before=geometry(prior)[0]
    d=distance(z["mask"])
    u=np.sqrt(np.mean(z["spread"].astype(float)**2,axis=-2))
    scores=z["scores"].astype(float)
    if u.shape!=(4,2,5,112) or np.any((z["keys"][:,0]==z["keys"][:,1]).all(-1)):
        raise ValueError("intervention pairing")
    out=[]
    for label,idx in zip(REGIONS,region(d)):
        row=dict(case=i,group=label,n=idx.sum())
        for name,v,prev in (("sd",u,before),("score",scores,None)):
            zero=v[:,:,0].transpose(0,2,1)[idx]
            real=v[:,:,2].transpose(0,2,1)[idx]
            change=real-zero
            row[name+"_zero"]=zero.mean()
            row[name+"_real"]=real.mean()
            row[name+"_delta"]=change.mean()
            row[name+"_cos"]=cosine(*change.T)
            row[name+"_same_sign"]=np.mean(change[:,0]*change[:,1]>0)
            row[name+"_seed_mse"]=np.mean((change[:,0]-change[:,1])**2)
            row[name+"_shrink"]=np.mean(change<0)
            if prev is not None:
                row[name+"_before"]=prev[idx].mean()
                row[name+"_renew"]=np.mean(zero-prev[idx,None])
        out.append(row)
    return out

def main(out,data):
    root=out.parent/"flow-student-1024-teacher-1937651"
    c=verified_teacher(root)
    old=out.parent/"flow-student-belief-response-1976551"
    if (digest(c)!=TEACHER or sha256(old/"receipts.csv")!=RECEIPTS or
            sha256(old/"analysis.tar.gz")!=ARCH):
        raise ValueError("archive identity")
    (out/"cases").mkdir(exist_ok=True)
    with (old/"receipts.csv").open(encoding="utf-8-sig") as f:
        ids={r["sha"]:int(r["case"]) for r in csv.DictReader(f)}
    rows={"matched":[],"time":[],"events":[],"skill":[]}
    for file in sorted((old/"branches").glob("*.npz")):
        if not committed(file):raise ValueError("missing intervention")
        with np.load(file) as z:
            rows["matched"]+=matched(ids.pop(sha256(file)),z)
    if ids or len(rows["matched"])!=128:raise ValueError("incomplete archive")
    print("PAIRED",len(rows["matched"]),flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        def jobs(indices,coef):
            return ((out,root,c,data,i,coef) for i in indices)
        coef=fit(np.mean([r["stat"] for r in pool.map(case,jobs(range(64),None))],0))
        count=0
        for i,r in enumerate(pool.map(case,jobs(range(896,1024),coef)),897):
            for name in ("time","events","skill"):
                rows[name].extend(dict(case=i,**u) for u in r[name])
            count+=r["frames"]
            if i%8==0:print("NATURAL",i,count,flush=True)
    if count!=23082:raise ValueError("frame count")
    files=["source.json"]
    atomic_json(out/"source.json",dict(revision=out.name,teacher=TEACHER,intervention=ARCH,
        coef=coef,fit=[1,64],held=[897,1024],frames=count))
    summary=[]
    for name,values in rows.items():
        table(out/(name+".csv"),values)
        files.append(name+".csv")
        groups={}
        for r in values:groups.setdefault((r.get("group","all"),r.get("lag",-1)),[]).append(r)
        for (g,h),sub in groups.items():
            for metric in sub[0].keys()-{"group","lag","case"}:
                q=interval([r[metric] for r in sub])
                summary.append(dict(source=name,region=g,lag=h,metric=metric,n=len(sub),
                                    value=q["mean"],lo=q["ci95"][0],hi=q["ci95"][1]))
    table(out/"summary.csv",summary)
    report_bundle(out,files+["summary.csv"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("LAW_OK",count,len(summary),flush=True)

if __name__=="__main__":main(*map(Path,sys.argv[1:]))
