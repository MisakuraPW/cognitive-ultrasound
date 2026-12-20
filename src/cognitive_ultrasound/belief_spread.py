"""One frozen CPU probe of the spatial support of CASL innovations. No network training."""
from pathlib import Path
import csv
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .belief_equation import (TEACHER,FIT,OLD,verified_teacher,read_case,fields,
    frames_for,sha256,digest,kernels,matrices,gain,atomic_json,read_json,table,report_bundle)
from .student_protocol import committed
from .preparation.common import atomic_npz

# 4 prior-only features; 5 signed innovations in each group (0 through 4).
# Equal dimension shared/depth. Position in a sector expressed in units of depth.
MODE={"history":list(range(4)), "fixed":list(range(9)),
      "shared":list(range(9))+list(range(19,29)),
      "depth":list(range(19)), "content":list(range(39))}
RIDGE=1e-4
STAGES=("joint",*MODE)
REGIONS=("all","free","d2","d3","mid","shallow_mid","deep_mid","outer")
RECEIPTS="c91d4b9f9044f88dbd3ec76291b04ac13c834319b831dc0ee270870afe891488"
RAD=np.linspace(-1,1,112)[None,:,None,None]


def taps(x):
    # both sides, no wrap. Do not count offset 0 twice.
    a=np.pad(x,((0,0),(0,0),(4,4)))
    return np.stack([x]+[a[...,4-j:116-j]+a[...,4+j:116+j] for j in range(1,5)],-1)


def geometry(mask,p):
    if mask.dtype!=bool or not np.all(mask.sum(1)==14):
        raise ValueError("measurement contract")
    idx=np.where(mask)[1].reshape(-1,14)
    distance=abs(idx[:,:,None]-np.arange(112)).min(1)
    return idx,np.stack([gain(p,j,True) for j in idx]),distance


def features(m,y,mask,geom):
    # Only the picked columns can enter. The first four terms are y-independent.
    idx,g,_=geom
    r=np.where(mask[:,None],y-m,0.)
    a=np.take_along_axis(r,idx[:,None],2)@g
    left=np.pad(m,((0,0),(0,0),(1,1)),mode="edge")
    up=np.pad(m,((0,0),(1,1),(0,0)),mode="edge")
    hist=np.stack([np.ones_like(m),m,left[...,2:]+left[...,:-2]-2*m,
                   up[:,2:]+up[:,:-2]-2*m],-1)
    t=taps(r)
    adj=np.pad(t,((0,0),(1,1),(0,0),(0,0)),mode="edge")
    vertical=.5*(adj[:,2:]+adj[:,:-2])-t
    count=taps(mask[:,None].astype(float)).sum(-1,keepdims=True)-1
    # A signed difference between source and destination appearance, not new target pixels.
    return a,np.concatenate([hist,t,t*RAD,t*(1.5*RAD**2-.5),vertical,t*count,
             taps(r*np.minimum(abs(r),1.)),taps(r*m)-t*m[...,None]],axis=-1)


def normal(x,y):
    v=np.column_stack((x.reshape(-1,39),y.ravel()))
    return v.T@v/len(v)


def fit(stat,pure=False):
    out={"joint":np.zeros(39)}
    for label,columns in MODE.items():
        ids=[k for k in columns if not pure or k>=4]
        if not ids: continue
        gram=stat[np.ix_(ids,ids)]
        penalty=RIDGE*np.diag(np.maximum(np.diag(gram),1e-8))
        coef=np.zeros(39)
        coef[ids]=np.linalg.solve(gram+penalty,stat[ids,-1])
        if not np.isfinite(coef).all(): raise FloatingPointError(label)
        out[label]=coef
    return out


def sample_case(a,cap=None):
    m=fields(a)["mean"][:cap].astype(float)
    mask=a["mask"][1:cap]
    y=np.zeros_like(m[1:])
    y.swapaxes(1,2)[mask]=a["measurements"][1:cap].reshape(-1,112)
    return m,y,mask


def statistics(m,y,mask,p):
    geom=geometry(mask,p)
    g=0.
    for start in range(0,len(y),8):
        s=slice(start,start+8)
        a,x=features(m[:-1][s],y[s],mask[s],tuple(v[s] for v in geom))
        g+=len(a)*normal(x,m[1:][s]-m[:-1][s]-a)
    return g/len(y)


def regions(d):
    shallow=np.arange(112)[None,:,None]<37
    deep=np.arange(112)[None,:,None]>=74
    d=d[:,None,:]
    mid=(d==2)|(d==3)
    return [d>=0,d>0,d==2,d==3,mid,mid&shallow,mid&deep,d>=4]


def scores(target,pred,d):
    # target [time,seeds,depth,line]. Residual cross is defined for two seeds only.
    signal=(target**2).mean(1)
    err=target-pred[:,None]
    residual=(err**2).mean(1)
    vals=[np.ones_like(signal),signal,residual]
    if target.shape[1]==2: vals.append(err[:,0]*err[:,1])
    return np.array([[np.sum(b*v) for v in vals] for b in regions(d)])


def rows(case,signal,stats):
    result=[]
    for label,a in stats.items():
        for region,vec in zip(REGIONS,a,strict=True):
            size,energy,err=vec[:3]
            if size==0: continue
            result.append(dict(case=case,signal=signal,method=label,region=region,
                n=int(size),energy=energy/size,mse=err/size,
                cross=vec[3]/size if len(vec)==4 else None))
    return result


def roll(m,y,mask,geom,weights,x):
    # Each arm evolves from its own previous mean, no refresh, clipping or teacher forcing.
    labels=["joint","shared","depth","content"]
    beta=np.stack([weights[k] for k in labels])
    z=np.repeat(m[:1],len(labels),axis=0)
    losses=[]
    for t,obs in enumerate(y):
        idx,g,d=geom
        # Reuse the physical operator across all policies at this time.
        with np.errstate(over="ignore",invalid="ignore"):
            a,h=features(z,obs[None],mask[t:t+1],(np.broadcast_to(idx[t],(len(z),14)),g[t],d[t]))
            z=z+a+np.einsum("bdak,bk->bda",h,beta)
            free=~mask[t]
            losses.append(np.stack([((z-m[t+1])**2).mean((1,2)),
                ((z-x[t+1])[:,:,free]**2).mean((1,2)),abs(z).max((1,2))],1))
    values=np.stack(losses)
    result={}
    for k,v in zip(labels,values.transpose(1,0,2),strict=True):
        ok=np.isfinite(v).all(1)&(v[:,2]<1e4)
        result[k]=dict(stable=bool(ok.all()),first_bad=None if ok.all() else int(np.where(~ok)[0][0]+1),
            mse=v[:,0].mean(),late=v[2*len(v)//3:,0].mean(),peak=v[:,2].max(),
            image_free=v[:,1].mean(),image_late=v[2*len(v)//3:,1].mean())
    return result


def natural(task):
    out,root,c,data,p,i,beta=task
    n=c["groups"]["train"][i]
    f=out/"cases"/(str(i)+(".npz" if beta is None else ".json"))
    if not f.exists():
        a=read_case(root,c,data,"train",n)
        m,y,mask=sample_case(a,64 if beta is None else None)
        if beta is None:
            atomic_npz(f,stat=statistics(m,y,mask,p))
        else:
            x=frames_for(data,"train",n)[...,0]
            if not np.array_equal(y,np.where(mask[:,None],x[1:],0.)):
                raise ValueError("misaligned measurements")
            geom=geometry(mask,p)
            sums={label:np.zeros((len(REGIONS),3)) for label in beta}
            for start in range(0,len(y),8):
                s=slice(start,start+8)
                g=tuple(v[s] for v in geom)
                j,h=features(m[:-1][s],y[s],mask[s],g)
                target=(m[1:][s]-m[:-1][s])[:,None]
                for k,b in beta.items():
                    sums[k]+=scores(target,j+h@b,g[2])
            # Paired complete-video stability on a fixed 32 of the held 128.
            rec=roll(m,y,mask,geom,beta,x) if i<928 else {}
            atomic_json(f,dict(rows=rows(i+1,"natural",sums),roll=rec,frames=len(m)))
    if beta is None:
        with np.load(f) as z:return z["stat"]
    return read_json(f)


def contrasts(z,p):
    m=z["prior"].astype(float)
    mask=z["mask"]
    geom=geometry(mask,p)
    base,h0=features(m,z["y"][:,0],mask,geom)
    real,h1=features(m,z["y"][:,2],mask,geom)
    if np.any(base) or not np.array_equal(h1[...,:4],h0[...,:4]):
        raise ValueError("zero-innovation control drift")
    f=z["f"].astype(float)
    return real,h1,h0,f[:,:,2]-m[:,None],f[:,:,2]-f[:,:,0],geom[2]


def intervention(root,p,beta):
    with (root/"receipts.csv").open(encoding="utf-8-sig") as f:
        ids={r["sha"]:int(r["case"]) for r in csv.DictReader(f)}
    paths={}
    stats={}
    for file in (root/"branches").glob("*.npz"):
        if not committed(file): raise ValueError("branch identity")
        i=ids.pop(sha256(file))
        paths[i]=file
        with np.load(file) as z:
            j,h,b,_,u,d=contrasts(z,p)
            stats[i]=normal(h-b,u.mean(1)-j)
    if ids or sorted(paths)!=list(range(32)):raise ValueError("missing intervention")
    folds={i:fit(np.mean([stat for k,stat in stats.items() if k%4!=i],axis=0),True) for i in range(4)}
    result=[]
    for i,file in sorted(paths.items()):
        with np.load(file) as z:
            j,h,b,step,response,d=contrasts(z,p)
            all_weights={**beta,**{"cv_"+k:v for k,v in folds[i%4].items() if k!="joint"}}
            result+=rows(i,"response",{k:scores(response,j+(h-b)@v,d) for k,v in all_weights.items()})
            result+=rows(i,"step",{k:scores(step,j+h@v,d) for k,v in beta.items()})
    return result,folds


def main(out,data):
    root=out.parent/"flow-student-1024-teacher-1937651"
    c=verified_teacher(root)
    old=out.parent/"flow-student-belief-response-1976551"
    path=out.parent/OLD/"fit.npz"
    if digest(c)!=TEACHER or sha256(path)!=FIT or sha256(old/"receipts.csv")!=RECEIPTS:
        raise ValueError("source drift")
    with np.load(path) as z:
        ops,meta=matrices(kernels(z["g"],z["v"])["k9"])
    p=ops["joint"]
    source=dict(rev=out.name,teacher=TEACHER,fit=FIT,branches=RECEIPTS,meta=meta,
        train=[1,64],train_cap=64,held=[897,1024],roll=[897,928],fold="case mod 4",ridge=RIDGE)
    atomic_json(out/"source.json",source)
    with ProcessPoolExecutor(max_workers=4) as pool:
        def tasks(ids,weights):
            return ((out,root,c,data,p,i,weights) for i in ids)
        stats=[]
        for stat in pool.map(natural,tasks(range(64),None)):
            stats.append(stat)
            if len(stats)%8==0: print("FIT",len(stats),flush=True)
        beta=fit(np.mean(stats,axis=0))
        branch,folds=intervention(old,p,beta)
        atomic_json(out/"coefficients.json",dict(natural=beta,folds=folds))
        table(out/"intervention.csv",branch)
        print("FROZEN",len(branch),flush=True)
        held=[]
        rollrows=[]
        count=0
        for i,r in enumerate(pool.map(natural,tasks(range(896,1024),beta)),897):
            held.extend(r["rows"])
            rollrows.extend(dict(case=i,method=k,**q) for k,q in r["roll"].items())
            count+=r["frames"]
            if i%8==0:print("HELD",i,count,flush=True)
    if count!=23082 or len(rollrows)!=128:raise ValueError("incomplete")
    table(out/"natural.csv",held)
    table(out/"roll.csv",rollrows)
    reduced=[]
    for group in (held,branch):
        for s,k,r in sorted({(q["signal"],q["method"],q["region"]) for q in group}):
            values=[q for q in group if (q["signal"],q["method"],q["region"])==(s,k,r)]
            baseline={q["case"]:q for q in group if (q["signal"],q["method"],q["region"])==(s,"joint",r)}
            rel=[1-q["mse"]/baseline[q["case"]]["mse"] for q in values]
            cross=[q["cross"] for q in values if q["cross"] is not None]
            reduced.append(dict(signal=s,method=k,region=r,cases=len(rel),gain=np.mean(rel),
                wins=int(np.sum(np.array(rel)>0)),cross=np.mean(cross) if cross else None))
    table(out/"summary.csv",reduced)
    from .predict_report import interval
    lines=[]
    for signal in ("natural","step","response"):
        group=held if signal=="natural" else branch
        for region in REGIONS:
            data0={q["case"]:q for q in group if q["signal"]==signal and q["region"]==region and q["method"]=="joint"}
            for label in sorted({q["method"] for q in group if q["signal"]==signal}):
                values=[q for q in group if (q["signal"],q["method"],q["region"])==(signal,label,region)]
                if not values: continue
                gains=[1-q["mse"]/data0[q["case"]]["mse"] for q in values]
                lo,hi=interval(gains)["ci95"]
                def ratio(k):
                    return 1-sum(q[k] for q in values)/sum(data0[q["case"]][k] for q in values)
                lines.append(dict(signal=signal,region=region,method=label,n=len(values),gain=np.mean(gains),
                    lo=lo,hi=hi,wins=sum(g>0 for g in gains),pooled=ratio("mse"),
                    repeat=ratio("cross") if signal!="natural" else None))
    table(out/"paired.csv",lines)
    summary=[]
    for label in ("joint","shared","depth","content"):
        sub=[q for q in rollrows if q["method"]==label]
        stable=[q for q in sub if q["stable"]]
        summary.append(dict(method=label,stable=len(stable),peak=max([q["peak"] for q in stable],default=None),
            **{k:np.mean([q[k] for q in stable]) if stable else None for k in ("mse","late","image_free","image_late")}))
    table(out/"stability.csv",summary)
    report_bundle(out,["source.json","coefficients.json","natural.csv","intervention.csv","roll.csv","summary.csv","paired.csv","stability.csv"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("SPREAD_OK",count,len(rollrows),flush=True)

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
