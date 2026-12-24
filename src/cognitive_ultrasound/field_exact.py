"""Known-posterior control for belief evolution. Simulations, never clinical scores."""
import sys
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .field_mechanism import W,LINES,read,write_json,write_rows,lock,seed_of

# One angular vector per depth band. Each band is an independent 112-D
# controlled system. All seven bands have the same budget and action timeline.
BANDS=7
R=2
N=W+R


def pooled(args):
    path,group=args
    mean=np.zeros((BANDS,W))
    moments=np.zeros((3,BANDS,W,W))
    frames=0
    for key in group:
        x=read(path/"train"/key)
        frames+=len(x)
        y=x.reshape(len(x),BANDS,16,W).mean(2).transpose(1,0,2)
        c=y.mean(1)
        m=y-c[:,None]
        mean+=c
        moments[0]+=c[:,:,None]*c[:,None,:]
        moments[1]+=m.transpose(0,2,1)@m/len(m[0])
        moments[2]+=m[:,:-1].transpose(0,2,1)@m[:,1:]/(len(m[0])-1)
    return mean,moments,frames


def factors(mean,mom):
    p=mom[0]-mean[:,:,None]*mean[:,None,:]
    pa,basis=np.linalg.eigh((p+p.transpose(0,2,1))*.5)
    p=(basis*np.maximum(pa,0.)[:,None])@basis.transpose(0,2,1)
    eig,u=np.linalg.eigh((mom[1]+mom[1].transpose(0,2,1))*.5)
    power=eig[:,-R:].clip(1.e-9)
    U=u[:,:,-R:]
    rho=np.einsum("bik,bij,bjk->bk",U,mom[2],U)/power
    # Noise is a modelling choice calibrated to the remaining variation.
    # It is not an estimate of physical electronic noise.
    noise=eig[:,:-R].clip(0).sum(1)/W
    return p,U,power,np.clip(rho,-.999,.999),noise.clip(1.e-8)


def fit(pool,data,names):
    tasks=[(data,names[i:i+20]) for i in range(0,len(names),20)]
    mean=np.zeros((BANDS,W))
    coeff=np.zeros((3,BANDS,W,W))
    frames=0
    for i,(mu,mom,n) in enumerate(pool.map(pooled,tasks)):
        mean+=mu
        coeff+=mom
        frames+=n
        if (i+1)%70==0:
            print("CALIBRATED",i+1,len(tasks),frames,flush=True)
    return factors(mean/len(names),coeff/len(names)),frames


def generate(params,n,seed):
    c,U,power,rho,var=params
    rng=np.random.default_rng(seed)
    val,axis=np.linalg.eigh(c)
    a=rng.normal(size=(BANDS,W))*np.sqrt(val.clip(0))
    anatomy=(axis@a[:,:,None])[:,:,0]
    latent=rng.normal(size=(n,BANDS,R))
    latent[0]*=np.sqrt(power)
    scale=np.sqrt(power*(1.-rho**2))
    for i in range(1,n):
        latent[i]=rho*latent[i-1]+scale*latent[i]
    truth=anatomy[None]+np.einsum("nbj,bij->nbi",latent,U)
    noisy=truth+rng.normal(size=truth.shape)*np.sqrt(var[None,:,None])
    return anatomy,latent,truth,noisy


def actions(n,seed):
    a=np.random.default_rng(seed).random((n,W)).argsort(1)[:,:LINES]
    a[0]=np.arange(0,W,W//LINES)
    return a


def projected_trace(c,U):
    return c.trace(axis1=1,axis2=2)-np.einsum("bik,bij,bjk->b",U,c,U)


def filtering(params,anatomy,observed,act,known=False):
    """Exact Kalman update of [C, a_t]. Measurements are columns of C + U a_t."""
    p,U,power,rho,noise=params
    n=len(act)
    eye=np.eye(LINES)[None]
    phi=np.ones((BANDS,N))
    phi[:,W:]=rho
    diag=np.arange(W,N)
    mean=np.zeros((BANDS,N))
    P=np.zeros((BANDS,N,N))
    P[:,diag,diag]=power
    if known:
        mean[:,:W]=anatomy
    else:
        P[:,:W,:W]=p
    proj0=projected_trace(P[:,:W,:W],U)
    Ut=U.transpose(0,2,1)
    store=np.empty((n,2,BANDS,W))
    ledger=np.zeros((n,5))
    sum_reduction=np.zeros(BANDS)
    for t,cols in enumerate(act):
        if t:
            mean*=phi
            P*=phi[:,:,None]
            P*=phi[:,None,:]
            P[:,diag,diag]+=power*(1-rho*rho)
        center=mean[:,:W]+(U@mean[:,W:,None])[:,:,0]
        Ua=U[:,cols]
        cross=P[:,:,cols]+P[:,:,W:]@Ua.transpose(0,2,1)
        s=cross[:,cols]+Ua@cross[:,W:]+eye*noise[:,None,None]
        gain=np.linalg.solve(s,cross.transpose(0,2,1)).transpose(0,2,1)
        residual=observed[t][:,cols]-center[:,cols]
        mean+=(gain@residual[:,:,None])[:,:,0]
        # P^+ = P^- - Cov(Z,Y) Var(Y)^{-1} Cov(Y,Z).
        P-=gain@cross.transpose(0,2,1)
        P=.5*(P+P.transpose(0,2,1))
        post=mean[:,:W]+(U@mean[:,W:,None])[:,:,0]
        store[t,0],store[t,1]=center,post
        dx=cross[:,:W]
        kc=gain[:,:W]
        drop=(dx*kc).sum((1,2))-((Ut@dx)*(Ut@kc)).sum((1,2))
        proj=projected_trace(P[:,:W,:W],U)
        sum_reduction+=drop
        if not np.allclose(proj+sum_reduction,proj0,atol=2.e-8,rtol=2.e-8):
            raise ArithmeticError("unaccounted static uncertainty")
        innovation=post-center
        q=innovation-(U@(Ut@innovation[:,:,None]))[:,:,0]
        ledger[t]=(drop.mean()/W,proj.mean()/W,(q*q).mean(),
                   np.mean(innovation**2),float(np.mean(residual**2)))
    return store,ledger,float(np.max(np.abs(proj+sum_reduction-proj0)))


def ranks(seq):
    # Per band, the latent physical motion has at most two spatial modes.
    y=seq.transpose(1,0,2)
    z=y.transpose(0,2,1)@y
    e=np.linalg.eigvalsh(z)[:,::-1].clip(0.)
    p=e/np.maximum(1.e-15,e.sum(1,keepdims=True))
    r=(p.cumsum(1)<.9).sum(1)+1
    return float(r.mean()),float(np.mean(1/(p*p).sum(1)))


def trial(task):
    i,n,seed,params=task
    obj,motion,truth,observed=generate(params,n,seed)
    a,b=actions(n,seed+1),actions(n,seed+2)
    y,ledger,gap=filtering(params,obj,observed,a)
    known,_,_=filtering(params,obj,observed,a,known=True)
    alt,_,_=filtering(params,obj,observed,b)
    row=dict(case=i,n=n,gap=gap)
    prior,post=y[:,0],y[:,1]
    model=prior[1:]-post[:-1]
    evidence=post[1:]-prior[1:]
    diff=post[1:]-post[:-1]
    if not np.allclose(diff,model+evidence):
        raise ArithmeticError("bad update accounting")
    def rms(seq):return float(np.mean(seq*seq))
    for k,v in (("motion",np.diff(truth,axis=0)),("unknown",diff),
                ("known",np.diff(known[:,1],axis=0)),("correct",evidence)):
        row[k+"_r90"],row[k+"_eff"]=ranks(v)
    row.update(step=rms(diff),predict=rms(model),innovation=rms(evidence),
               cross=2*float(np.mean(model*evidence)),angle_mse=rms(post-truth),
               alt_mse=rms(alt[:,1]-truth),acquisition_mse=rms(alt[:,1]-post),
               expected_gain=float(ledger[:,0].sum()),accumulated=float(ledger[:,2].sum()),
               gain8=float(ledger[:8,0].sum()),gain32=float(ledger[:32,0].sum()),
               remaining=float(ledger[-1,1]))
    U=params[1]
    centered=np.concatenate([post[:,3],alt[:,1,3]],0)
    # Two coordinates orthogonal to the motion space, determined by the
    # appearance covariance alone; never fit to the displayed sample.
    q=np.eye(W)-U[3]@U[3].T
    _,directions=np.linalg.eigh(q@params[0][3]@q)
    profiles=(centered-obj[3])@directions[:,-2:]
    axes=np.concatenate([motion[:,3],profiles[:n],profiles[n:]],1)
    return row,ledger,axes


def main(out,data,workers):
    names,limits,digest=lock()
    # Existing version-matched index is optional. Only lengths, no validation
    # or test intensities, determine duration or example choice.
    lengths=None
    for f in sorted(out.parent.glob("mechanism-*/lengths.json")):
        idx=json.loads(f.read_text())
        if idx["split"]==digest:
            lengths=idx["lengths"]["val"]
            break
    if lengths is None:
        lengths=[read(data/"val"/v,True) for v in names["val"]]
    if len(lengths)!=500 or sum(lengths)!=limits["val"]["frames"]:
        raise ValueError("wrong simulation durations")
    index=int(np.argsort(lengths,kind="stable")[len(lengths)//2])
    with ProcessPoolExecutor(workers) as pool:
        params,frames=fit(pool,data,names["train"])
        if frames!=limits["train"]["frames"]:
            raise ValueError("wrong train count")
        _,_,power,rho,v=params
        fraction=power.sum(1)/(power.sum(1)+v*W)
        times=[]
        stats=[]
        instance=[]
        tasks=[(i,n,seed_of("controlled-v1-"+str(i)),params) for i,n in enumerate(lengths)]
        for i,(row,ledger,axes) in enumerate(pool.map(trial,tasks,chunksize=2)):
            stats.append(row)
            times.append(ledger[:min(lengths)])
            if i==index:
                for t,(a,b,x1,x2,y1,y2) in enumerate(axes):
                    instance.append(dict(t=t,z1=a,z2=b,orth1=x1,orth2=x2,other1=y1,other2=y2))
            if (i+1)%50==0:
                print("KNOWN_BELIEF",i+1,len(tasks),flush=True)
    write_rows(out/"exact-cases.csv",stats)
    curve=[]
    for t,(a,b,x,y,nu) in enumerate(np.mean(times,0)):
        curve.append(dict(t=t,expected_reduction=a,remaining=b,empirical=x,innovation=y,residual=nu))
    write_rows(out/"exact-time.csv",curve)
    write_rows(out/"example.csv",instance)
    mean={k:float(np.mean([r[k] for r in stats])) for k in stats[0] if k!="case"}
    result=dict(split=digest,experiment="exact linear Gaussian, simulated only",train_frames=frames,
                periods=sum(lengths),subjects=len(lengths),bands=BANDS,sample=index,mean=mean,
                motion_fraction=fraction.tolist(),rho=rho.tolist(),noise_variance=v.tolist(),
                max_balance_error=max(r["gap"] for r in stats))
    write_json(out/"exact.json",result)
    write_json(out/"complete.json",dict(split=digest,simulated=len(lengths),frames=sum(lengths)))
    print("EXACT_OK",mean,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
