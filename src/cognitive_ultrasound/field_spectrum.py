"""Shared versus history-specific dimensions of learning a previously unknown object.

On the same masks as field_exact, integrate the conditional renewal covariance
exactly, including changes before and after the first exposure. On real clips
the same angular coordinates are only a reference frame, never a physical label.
"""
import json
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .field_exact import W,N,BANDS,fit,actions
from .field_mechanism import lock,seed_of,write_json,write_rows
from .field_controls import image,trace

CUTS=("cold","early","middle","late","warm","all")
DIMS=(1,2,4,8,16,32,64,96,112)


def increments(bounds):
    # Initial, after frame 1, 8, 32, and T (one-based). Warm excludes the first exposure.
    a,b,c,d,e=bounds
    pieces=np.stack((a-b,b-c,c-d,d-e,b-e,a-e))
    np.testing.assert_allclose(pieces[:4].sum(0),pieces[-1],atol=2.e-10)
    return pieces


def known_gram(params,act):
    """For fixed actions D = E sum_t (Q u_t)(Q u_t)' over the observations."""
    c,U,power,rho,noise=params
    if len(act)<33:raise ValueError("too few frames")
    Q=np.eye(W)-U@U.transpose(0,2,1)
    Q=(Q+Q.transpose(0,2,1))*.5
    p=np.zeros((BANDS,N,N))
    p[:,:W,:W]=c
    idx=np.arange(W,N)
    p[:,idx,idx]=power
    phi=np.ones((BANDS,N))
    phi[:,W:]=rho
    process=power*(1-rho*rho)
    diag=np.eye(act.shape[-1])[None]*noise[:,None,None]
    def posterior():
        return Q@p[:,:W,:W]@Q
    bounds=[posterior()]
    for t,cols in enumerate(act):
        if t:
            p*=phi[:,:,None]
            p*=phi[:,None,:]
            p[:,idx,idx]+=process
        u=U[:,cols]
        a=p[:,:,cols]+p[:,:,W:]@u.transpose(0,2,1)
        v=a[:,cols]+u@a[:,W:]+diag
        gain=np.linalg.solve(v,a.transpose(0,2,1)).transpose(0,2,1)
        p-=gain@a.transpose(0,2,1)
        p=.5*(p+p.transpose(0,2,1))
        if t+1 in (1,8,32,len(act)):
            bounds.append(posterior())
    z=increments(bounds)
    return (z+z.swapaxes(-1,-2))*.5


def angular_stats(seq,U):
    """Project increments to angular coordinates shared across experiments.

    seq is [T-1, 56, 112] (low-band depth pixels). No fitted coefficients
    come from this case. Use strictly aligned consecutive increments.
    """
    t=len(seq)+1
    if seq.shape[1:]!=(56,W) or t<33:raise ValueError("invalid geometry or duration")
    y=seq.reshape(t-1,BANDS,8,W).mean(2,dtype='d').transpose(1,0,2)
    total=(y**2).sum((0,2))/(BANDS*W)
    parallel=((y@U)**2).sum((0,2))/(BANDS*W)
    z=y-(y@U)@U.transpose(0,2,1)
    out={}
    accum=[]
    for tag,start,end in (("early",0,7),("middle",7,31),("late",31,t-1),("warm",0,t-1)):
        den=float(total[start:end].sum())
        num=float(parallel[start:end].sum())
        out[tag+"_power"]=den/(end-start)
        out[tag+"_projection"]=num/max(den,1.e-20)
        accum.append(z[:,start:end].transpose(0,2,1)@z[:,start:end]/(end-start))
    if not np.allclose(np.stack(accum).trace(axis1=-1,axis2=-2).mean(1)/W,
            [out[s+"_power"]*(1.-out[s+"_projection"]) for s in CUTS[1:-1]],atol=1.e-9):
        raise ArithmeticError("projected energies disagree")
    return out,np.stack(accum)


def spectra(mats):
    e=np.linalg.eigvalsh(mats)[...,::-1]
    if (e<(-1.e-7*np.maximum(1.,e[...,:1]))).any():
        raise ArithmeticError("covariance decrement must be PSD")
    return e.clip(0.)


def task(arg):
    data,case,name,param=arg
    x=image(data,"val",name)
    u=param[1]
    act=actions(len(x),seed_of("controlled-v1-"+str(case))+1)
    gram=known_gram(param,act)
    delta,mask,*_=trace(x,seed_of(name))
    row=dict(case=case,frames=len(x))
    matrices=[gram]
    for key,seq in (("truth",np.diff(x,axis=0)),("held",mask[:,None]*delta)):
        stats,ang=angular_stats(seq,u)
        row.update({key+"_"+k:v for k,v in stats.items()})
        matrices.append(ang)
    cats=np.concatenate(matrices)
    power=spectra(cats)
    vol=power.sum(-1)
    for i,tag in enumerate(CUTS):
        row[tag+"_energy"]=float(vol[i].mean()/W)
        row[tag+"_oracle_r90"]=float((1+(power[i].cumsum(-1)<.9*vol[i,:,None]).sum(-1)).mean())
    return case,row,cats,power


def cross_energy(source,target):
    # Distinct depth bands get distinct angular bases. Pool energy, not PCs.
    _,v=np.linalg.eigh(source)
    v=v[...,::-1]
    proj=((target@v)*v).sum(-2)
    return proj.sum(-2).clip(0.)


def r90(power):
    s=power.sum()
    return 0 if s<=0 else int((power.cumsum()<.9*s).sum()+1)


def compare(grams,oracle):
    a,b=grams
    shared=cross_energy(a,b)+cross_energy(b,a)
    upper=spectra(a+b).sum(-2)
    best=oracle.sum(-2)
    out=[]
    labels=["sim_"+c for c in CUTS]+[f"{kind}_{tag}" for kind in ("truth","held")
                                              for tag in CUTS[1:-1]]
    if len(labels)!=len(shared):
        raise ValueError("matrix plan")
    for tag,usable,insample,optimal in zip(labels,shared,upper,best,strict=True):
        den=optimal.sum()
        if not np.allclose([insample.sum(),usable.sum()],den,rtol=1.e-7,atol=1.e-7):
            raise ArithmeticError("total energy")
        if ((optimal-insample).cumsum() < -1.e-7*max(1.,den)).any():
            raise ArithmeticError("history-specific ordering")
        if ((insample-usable).cumsum() < -1.e-7*max(1.,den)).any():
            raise ArithmeticError("shared ordering")
        line=dict(object=tag,estimated_r90=r90(usable),pooled_r90=r90(insample),
                  history_r90=r90(optimal))
        for name,q in (("general",usable),("pooled",insample),("history",optimal)):
            line.update({name+str(k):float(q[:k].sum()/max(den,1.e-25)) for k in DIMS})
        out.append(line)
    return out

def piece(args):
    data,ids,param=args
    s=None
    rows=[]
    for case,name in ids:
        i,row,g,p=task((data,case,name,param))
        if s is None:
            s=np.zeros((2,*g.shape))
            vals=np.zeros_like(p)
        s[i%2]+=g
        vals+=p
        rows.append(row)
    return s,vals,rows


def main(out,data,nproc):
    names,limits,digest=lock()
    if len(names["val"])!=500:raise ValueError("diagnostic fold")
    with ProcessPoolExecutor(nproc) as pool:
        params,total=fit(pool,data,names["train"])
        if total!=limits["train"]["frames"]:raise RuntimeError("train index")
        # The shared angular directions come only from the complete training fold.
        basis=out/"basis.npz"
        np.savez(basis,axes=params[1],signature=np.array(digest))
        ids=list(enumerate(names["val"]))
        tasks=[(data,ids[j:j+20],params) for j in range(0,len(ids),20)]
        arrays=None
        rows=[]
        for a,v,rs in pool.map(piece,tasks):
            if arrays is None:
                arrays=np.zeros_like(a)
                vals=np.zeros_like(v)
            arrays+=a
            vals+=v
            rows.extend(rs)
            print("PROJECTED",len(rows),flush=True)
    if sum(r["frames"] for r in rows)!=limits["val"]["frames"]:
        raise ValueError("validation coverage")
    profile=compare(arrays,vals)
    mean={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!="case"}
    summary=dict(split=digest,train=total,validation=sum(r["frames"] for r in rows),
                 cases=len(rows),mean=mean,profile=profile)
    write_rows(out/"spectrum-cases.csv",rows)
    write_rows(out/"spectrum.csv",profile)
    write_json(out/"spectrum.json",summary)
    write_json(out/"complete.json",dict(split=digest,cases=len(rows)))
    print("SPECTRUM_OK",{z["object"]:(z["estimated_r90"],z["history_r90"]) for z in profile},flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
