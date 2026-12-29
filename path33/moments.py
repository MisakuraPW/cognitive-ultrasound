"""Condition-level bridge between observable action risk and flow fitting.

Only training videos form the conditional laws of possible local readouts.
The fixed E7 decoders and outcome moments are trained on opposite folds.
Keep a branch's returns separate from the available decision information.
"""
import os
import json
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from meas27.events import (Events,plan,CENTERS,DEPTHS,SPLIT,vmean,interp_fit,predict,
                           write_json,write_rows)
from meas27.paired import packet
from meas27.coupling import cells,partition,J,M
from .audit import paired

D=8
DIM=3*D
TOL=1e-12
REPS=512
SOURCES=("noise","centered","historical","refreshed")


def mom(x,w):
    w=w/w.sum()
    u=w@x
    r=x-u
    return u,(r.T*w)@r


def group_stats(x,w,groups):
    if min(map(len,groups))<40:
        raise ValueError("insufficient support")
    a,b=zip(*(mom(x[ix],w[ix]) for ix in groups))
    return np.stack(a),np.stack(b)


def roots(a):
    eig,u=np.linalg.eigh((a+a.swapaxes(-2,-1))*.5)
    if np.any(eig<=0):
        raise ValueError("non-positive eigenvalue")
    def mul(e):
        return (u*e[...,None,:])@u.swapaxes(-2,-1)
    return mul(eig**.5),mul(eig**(-.5))


def stable(a):
    """Matched isotropic ridge cancels from both arms' expected MSE gap."""
    return a+np.eye(a.shape[-1])*(np.trace(a,axis1=-2,axis2=-1)[...,None,None]/DIM*1e-4+1e-10)


def otmap(a,b):
    p,pinv=roots(a)
    q,_=roots(p@b@p)
    return pinv@q@pinv


def fit_velocity(a,b,t,cross=None):
    """Least-squares linear velocity for a paired, centred joint law.

    cross = Cov(start,end). For Gaussians the affine law is the population
    conditional expectation. For general distributions it is only its projection.
    """
    dr=t*b-(1-t)*a
    scat=(1-t)**2*a+t*t*b
    if cross is not None:
        dr=dr+(1-t)*cross.swapaxes(-2,-1)-t*cross
        scat=scat+t*(1-t)*(cross+cross.swapaxes(-2,-1))
    return np.linalg.solve(scat,dr.swapaxes(-2,-1)).swapaxes(-2,-1)


def integrate(a,b,nfe,ot=False,heun=False):
    if nfe<=0 or (heun and nfe%2):
        raise ValueError(nfe)
    c=a@otmap(a,b).swapaxes(-2,-1) if ot else None
    n=nfe//2 if heun else nfe
    u,_=roots(a)
    for j in range(n):
        v=fit_velocity(a,b,j/n,c)@u
        if heun:
            v=.5*(v+fit_velocity(a,b,(j+1)/n,c)@(u+v/n))
        u=u+v/n
    return u


def contrast(z):
    a,b,t=np.split(z,3,axis=-1)
    return ((b-t)**2-(a-t)**2).mean(-1)


def terms(u,s):
    d=np.diagonal(s,axis1=-2,axis2=-1)
    marginal=(d[...,D:2*D]-d[...,:D]).mean(-1)
    both=s[...,D:2*D,2*D:]-s[...,:D,2*D:]
    association=-2*np.diagonal(both,axis1=-2,axis2=-1).mean(-1)
    return np.stack((contrast(u),marginal,association),-1)


def freeze_corr(s0,s1):
    sd=lambda a:np.maximum(np.diagonal(a,axis1=-2,axis2=-1),1.e-20)**.5
    r=sd(s1)/sd(s0)
    return s0*r[...,None,:]*r[..., :,None]


def decide(d):
    return np.where(np.abs(d)<TOL,.5,(d>0).astype(float))


def outcomes(e):
    return np.column_stack([e.take(j,"target") for j in (0,1)]).astype('d')


def train_readers(ev,fold):
    # Exactly the first eight E7 outputs, same design and regularizer. No
    # unmeasured sample enters packet() even during replay of the other branch.
    y=outcomes(ev)
    models={}
    for a in ("A","B"):
        grams=np.zeros((2,59,59))
        prods=np.zeros((2,59,D))
        for s in ev.blocks():
            f=packet(ev,s,a)
            m=np.column_stack((np.ones(len(f)),f))
            if m.shape[1]!=grams.shape[1]:
                raise ValueError("packet width")
            for k in (0,1):
                sel=fold[s]==k
                z=m[sel].T*ev.w[s][sel]
                grams[k]+=z@m[sel]
                prods[k]+=z@y[s][sel]
        for k,g in enumerate(grams):
            ridge=.002*np.maximum(g.diagonal()[1:]-g[0,1:]**2/g[0,0],1.e-7)
            g[1:,1:]+=np.diag(ridge)
            models[a,k]=np.linalg.solve(g,prods[k])
    return models


def packets(ev,models,k):
    x=np.empty((ev.n,DIM))
    for s in ev.blocks():
        for j,a in enumerate(("A","B")):
            x[s,j*D:(j+1)*D]=predict(packet(ev,s,a),models[a,k])
    x[:,2*D:]=outcomes(ev)
    return x


def conditional(x,w,old,new,seed):
    groups=partition(new,M*J)
    u,c=group_stats(x,w,groups)
    pu,pc=group_stats(x,w,partition(old,M))
    pu=np.repeat(pu,J,0)
    pc=np.repeat(pc,J,0)
    v=terms(u,c)
    target=v.sum(-1)
    # Independent, direct action-value calculation, with no sampling or ODE.
    empirical=np.array([np.average(contrast(x[g]),weights=w[g]) for g in groups])
    discrepancy=np.max(abs(empirical-target))
    if discrepancy>1e-10:
        raise ValueError("risk identity")
    scores={"past":terms(pu,pc).sum(-1),"mean":v[:,0],"marginals":v[:,:2].sum(-1),
            "old_correlation":terms(u,freeze_corr(pc,c)).sum(-1),
            "joint":target,"direct_risk":empirical,"coin":np.zeros_like(target)}
    g0=stable(pc)
    dest=stable(c)
    diag=np.eye(DIM)
    # Single global scale for a noise-only source; dependence and location
    # are added separately. Linear mean paths reach the exact centre at one step.
    _,prior=mom(x,w)
    iso=np.broadcast_to(diag*max(np.trace(prior)/DIM,1.e-8),c.shape)
    low=np.trace(g0,axis1=-2,axis2=-1)[:,None,None]/DIM*diag
    covs=dict(noise=iso,centered=iso,historical=g0,refreshed=.75*g0+.25*low)
    transport={}
    diagnostics=[]
    def inspect(key,m,err,mu):
        cov=m@m.swapaxes(-2,-1)
        values=terms(u,cov).sum(-1)
        scores[key]=values
        transport[key]=m
        return dict(policy=key,mean_shift_sq=float(np.mean(np.sum((u-mu)**2,1))),
                    covariance_rel=float(np.linalg.norm(cov-dest)/np.linalg.norm(dest)),
                    same_rank=float((decide(values)==decide(target)).mean()),
                    gap_mae=float(np.abs(values-target).mean()),exactness=err)
    for source,mat in covs.items():
        for n in (1,2,4,8):
            diagnostics.append(inspect(source+"_E"+str(n),integrate(mat,dest,n),
                                  "Euler",np.zeros_like(pu) if source=="noise" else pu))
        if source=="historical":
            for n in (2,4,8):
                diagnostics.append(inspect(source+"_H"+str(n),integrate(mat,dest,n,heun=True),
                                     "Heun",pu))
            diagnostics.append(inspect("historical_ot_E1",integrate(mat,dest,1,ot=True),
                                    "Gaussian OT coupling",pu))
            if diagnostics[-1]["covariance_rel"]>1.e-5:
                raise ValueError("OT affine exactness")
    # Residual location alone cannot help in this affine family with exact drift.
    np.testing.assert_allclose(scores["noise_E2"],scores["centered_E2"])
    direct=roots(dest)[0]
    diagnostics.append(inspect("affine",direct,"one direct Gaussian map",np.zeros_like(pu)))
    probs={name:decide(v) for name,v in scores.items()}
    rng=np.random.default_rng(seed)
    # Use the same base Gaussian variates between methods. Repeated empirical
    # samples come from the training cells only, never from one test video.
    for k in (4,16,64):
        labels=("affine","historical_E2","historical_E8","historical_ot_E1","noise_E2")
        acc={name:np.zeros(len(u)) for name in (*labels,'empirical')}
        for j in range(len(groups)):
            h=groups[j]
            z=rng.normal(size=(REPS,k,DIM))
            for name in labels:
                y=u[j]+z@transport[name][j].T
                acc[name][j]=decide(contrast(y).mean(1)).mean()
            ix=rng.choice(h,size=(REPS,k),p=w[h]/w[h].sum())
            acc["empirical"][j]=decide(contrast(x[ix]).mean(1)).mean()
        for name,d in acc.items():
            probs[name+"_K"+str(k)]=d
    return probs,v,scores,diagnostics,float(discrepancy),[len(g) for g in groups]

def aggregate(ev,models,k,group,probs):
    """Plan by past and current anchors. Compute actual branch losses only after this."""
    actions=np.stack(list(probs.values()),1)
    z=packets(ev,models,k)
    a,b,t=np.split(z,3,1)
    output=[]
    # Exact marginalisation of the action randomisation. The bootstrap unit
    # is a whole video. Repeated Monte Carlo samples are not independent cases.
    for j in (slice(None),slice(0,4),slice(4,None)):
        left=((a[:,j]-t[:,j])**2).mean(1)
        right=((b[:,j]-t[:,j])**2).mean(1)
        output.append(np.stack([vmean(right+actions[group,i]*(left-right),ev.video)
                                for i in range(actions.shape[1])],1))
    mass=np.stack([vmean((group==g).astype(float),ev.video) for g in range(M*J)],1).mean(0)
    actual=contrast(z)
    by_group=np.bincount(group,weights=actual*ev.w,minlength=M*J)/len(ev.lengths)
    return np.stack(output,2),mass,by_group


def one(args):
    dest,wide,p,band=args
    design=plan(p,wide)
    ident=f"{'set' if wide else 'edge'}-{p}-{DEPTHS[band]}"
    out=dest/(ident+".npz")
    if out.exists():
        return ident
    t0=time.monotonic()
    def get(s):
        return Events.read(s,band,design)
    ev=get("train")
    fold=np.arange(len(ev.lengths))%2
    np.random.default_rng(2701).shuffle(fold)
    ix=fold[ev.video]
    # Only the 9x5 history/innovation bins are used. Future S and candidates
    # never enter grouping. Calling cells with wide=True disables the S code.
    old,new,_,fitted=cells(ev,True)
    models=train_readers(ev,ix)
    policies=[]
    grps=[]
    traces=[]
    errors=[]
    for k in (0,1):
        use=ix!=k
        z=packets(ev,models,k)[use]
        prob,val,scores,diag,err,support=conditional(z,ev.w[use],old[use],new[use],33+p+100*band+1000*k)
        errors.append(err)
        del z
        policies.append(prob)
        traces+= [dict(cell=ident,fold=k,**v) for v in diag]
        for j in range(M*J):
            grps.append(dict(cell=ident,fold=k,condition=j,events=support[j],
                location=val[j,0],marginal=val[j,1],association=val[j,2],
                **{name:float(v[j]) for name,v in scores.items()}))
    del ev,old,new
    n=list(policies[0])
    vals={}
    assert n==list(policies[1])
    for s in ("val","test"):
        ev=get(s)
        _,group,_,_=cells(ev,True,fitted)
        accum=[]
        for k,pr in enumerate(policies):
            array,freq,measured=aggregate(ev,models,k,group,pr)
            accum.append(array)
            for j in range(M*J):
                g=grps[k*M*J+j]
                g[s+"_mass"]=freq[j]
                g[s+"_gap_sum"]=measured[j]
        vals[s]=np.mean(accum,0)
        vals[s+"_events"]=ev.n
    if max(errors)>1.e-10:
        raise ValueError("identity")
    write_rows(dest/(ident+"-terms.csv"),grps)
    write_rows(dest/(ident+"-paths.csv"),traces)
    with out.with_suffix(".tmp").open("wb") as f:
        np.savez(f,**vals,methods=np.array(n),errors=np.array(errors))
    out.with_suffix(".tmp").replace(out)
    print("condition",ident,"seconds",round(time.monotonic()-t0,1),"error",max(errors),flush=True)
    return ident


def report(out,which,codes,counts):
    import csv
    full={}
    table=[]
    for s in ("val","test"):
        outcomes=[]
        traces=[]
        methods=None
        maximum=0.
        for code in codes:
            with np.load(out/(code+".npz"),allow_pickle=False) as z:
                if methods is None:
                    methods=z['methods'].tolist()
                if z['methods'].tolist()!=methods or int(z[s+"_events"])!=counts[s][1]-4*counts[s][0]:
                    raise ValueError("event mismatch")
                outcomes.append(z[s])
                maximum=max(maximum,z["errors"].max())
            with (out/(code+"-terms.csv")).open(encoding="utf8") as h:
                traces+=list(csv.DictReader(h))
        x=np.mean(outcomes,0)
        # No multiplicity or model-refit uncertainty correction.
        if x.shape!=(counts[s][0],len(methods),3) or not np.isfinite(x).all():
            raise ValueError("missing video")
        p={key:i for i,key in enumerate(methods)}
        for j,term in enumerate(("dual","late","now")):
            for name,i in p.items():
                v=x[:,i,j]
                row=dict(split=s,comparison=which,task=term,arm=name,mse=v.mean())
                for base in ('past','marginals','joint','coin'):
                    b=x[:,p[base],j]
                    diff=b-v
                    row['gain_'+base]=float(diff.mean())
                    row['pct_'+base]=float(100*diff.mean()/b.mean())
                    if term=='dual':
                        vals=paired(diff)
                        row['lo_'+base],row['hi_'+base]=vals['lo'],vals['hi']
                    else:
                        row['lo_'+base],row['hi_'+base]='',''
                table.append(row)
        np.testing.assert_allclose(x[:,p["direct_risk"]],x[:,p["joint"]],atol=1e-10)
        w=np.array([float(r[s+'_mass']) for r in traces])
        w=w/w.sum()
        a=np.array([[float(r[k]) for k in ("location","marginal","association")] for r in traces])
        def arr(name):
            return np.array([float(r[name]) for r in traces])
        diag=dict(split=s,comparison=which,cases=len(x),max_identity_error=float(maximum),
                  mean_abs=(w@np.abs(a)).tolist(),events_per_geometry=counts[s][1]-4*counts[s][0])
        diag['changed']={name:float(w@abs(decide(arr(name))-decide(arr('joint'))))
                for name in ("past","mean","marginals","old_correlation","historical_E2",
                             "historical_E8","historical_ot_E1","affine","direct_risk")}
        full[s]=diag
        write_rows(out/(which+"-"+s+"-videos.csv"),[dict(index=i,
                  **{key:x[i,j,0] for key,j in p.items()}) for i in range(len(x))])
    write_rows(out/(which+"-summary.csv"),table)
    return full


def main():
    out=Path(os.environ["P33_FOLDER"])
    cfg=json.loads((Path(os.environ["M27_ROOT"])/"echo/ok.json").read_text())
    if cfg['split']!=SPLIT or cfg["counts"]!={"train":[6985,1222063],"val":[500,84953],"test":[500,88167]}:
        raise ValueError("unexpected cohort")
    plan0=dict(revision=os.environ["P33_REV"],task="moments",job=os.environ["SLURM_JOB_ID"],
               source=cfg,mc_reps=REPS,groups=M*J,targets="equal t and t+1 MSE",
               train_events_per_geometry=cfg['counts']['train'][1]-4*cfg["counts"]["train"][0])
    write_json(out/"plan.json",plan0)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for wide in (False,True):
            which="set" if wide else "edge"
            tasks=[(out,wide,p,b) for p in CENTERS for b in range(len(DEPTHS))]
            plan0[which]=report(out,which,list(pool.map(one,tasks)),cfg['counts'])
            write_json(out/"interim.json",plan0)
    write_json(out/"ok.json",plan0)
    print("COMPLETE",plan0,flush=True)


if __name__=="__main__":
    main()
