"""Frozen sparse-prefix prediction of the later CASL kernel, same weights, val only."""
from pathlib import Path
import sys
import numpy as np
import h5py
from scipy.stats import spearmanr, rankdata
from scipy.ndimage import correlate1d

from .belief_equation import FIT, OLD, kernels, fit, matrices, gain
from .preparation.common import digest, read_frames, atomic_json, read_json
from .predict_report import table, interval
from .student_protocol import report_bundle
from .speedbench import fingerprint
from .provenance import sha256

MANIFEST='56469ac24bd8cb31c24ecb1793ff203f1e54328309ad312d110c3e6a7309d30d'
WIDTH=(-10.919263525153681,13.839631060136263)
COEF=np.array([[-1.601647736045963,1.8534129870652019],
               [-3.0289072613763364,3.5619228053703913],
               [-3.2756105114729475,4.094771461272582],
               [-0.7345823960111201,1.6057571471695185],
               [2.277668350052485,-1.5594019392656935],
               [-0.6885621781945205,1.5565333775522507],
               [-3.2151628464693873,4.026226325735954],
               [-2.8693162197526867,3.3771003432082893],
               [-1.4718635591613107,1.7033189650184037]])


def prefix(y,mask,p):
    # This function has no access to the reference movie or the CASL posterior.
    if len(y)!=32 or len(mask)!=32 or not np.all(mask.sum(1)==14):
        raise ValueError('prefix')
    h=np.flatnonzero(mask[0])
    u=np.stack([np.interp(np.arange(112),h,row[h]) for row in y[0]])
    numerator=denominator=0.
    for t in range(1,32):
        h=np.flatnonzero(mask[t])
        d=(y[t][:,h]-u[:,h])@gain(p,h,True)
        u+=d
        if t>=4:
            left,right=d[:,:-1],d[:,1:]
            numerator+=np.sum(left*right)
            denominator+=.5*np.sum(left**2+right**2)
    if denominator==0:
        raise ValueError('zero innovation')
    z=numerator/denominator
    return z,WIDTH[0]+WIDTH[1]*z,COEF[:,0]+COEF[:,1]*z


def analyze(mask,y,m,x,w):
    if not np.array_equal(y,np.where(mask[:,None],x,0)) or not (mask.sum(1)==14).all():
        raise ValueError('observation mismatch')
    out=dict(frames=len(x),eligible=int(len(x)>36))
    if len(x)<32:
        return out
    p=matrices(w)[0]['joint']
    z,pred,khat=prefix(y[:32],mask[:32],p)
    dx=np.diff(x[:32].astype(float),axis=0)
    l,r=dx[...,2:],dx[...,:-2]
    c2=np.sum(l*r)/np.sqrt(np.sum(l*l)*np.sum(r*r))
    out.update(z=z,width_pred=pred,c2=c2,**{f'pred{j}':v for j,v in enumerate(khat)})
    if len(x)<=36:
        return out
    m,mask,y=m[32:].astype(float),mask[32:],y[32:].astype(float)
    opt=fit(m,y,mask)
    out.update(width=.5*(opt.sum()/opt[4]-1),**{f'opt{j}':v for j,v in enumerate(opt)})
    delta=np.diff(m,axis=0)
    innovation=(y[1:]-m[:-1])*mask[1:,None]
    for label,k in [('shared',w),('predicted',khat),('hindsight',opt),('joint',None)]:
        if k is not None:
            u=correlate1d(innovation,k,axis=-1,mode='constant')
        else:
            u=np.stack([e[:,h]@gain(p,h,True) for e,h in
                        zip(innovation,map(np.flatnonzero,mask[1:]))])
        err=np.square(delta-u).mean(1)
        out[label]=float(err.mean())
        out[label+'_free']=float(err[~mask[1:]].mean())
    if not np.isfinite(list(out.values())).all():
        raise ValueError("nonfinite")
    return out


def rank_ci(x,y):
    # Re-rank within every resample (including duplicates).
    pick=np.random.default_rng(4071).integers(len(x),size=(2000,len(x)))
    def ranks(z):
        a=rankdata(z[pick],axis=1)
        a-=a.mean(1,keepdims=True)
        return a/np.linalg.norm(a,axis=1,keepdims=True)
    values=(ranks(x)*ranks(y)).sum(1)
    return dict(rho=float(spearmanr(x,y)[0]),ci95=np.quantile(values,[.025,.975]))


def summarize(rows,w):
    valid=[r for r in rows if r['eligible']]
    v=lambda key: np.array([r[key] for r in valid])
    s=dict(n=len(valid),short=len(rows)-len(valid),frames=sum(r['frames'] for r in rows),
           targets=sum(r['frames']-33 for r in valid))
    for k in ['z','c2','width_pred']:
        s[k+'_width']=rank_ci(v(k),v('width'))
    s['z_c2']=rank_ci(v('z'),v('c2'))
    for k in ['predicted','shared','hindsight','joint']:
        for suffix in ('','_free'):
            a=v(k+suffix)
            base=v('shared'+suffix)
            s[k+suffix]=dict(**interval(a),better=int((a<base).sum()),change=interval(a-base),
                             improvement=interval(1-a/base))
    for tag,pred in [('pred',v('width_pred')),('shared',.5*(w.sum()/w[4]-1))]:
        d=pred-v('width')
        s[tag+'_width_mae']=interval(abs(d))
        s[tag+'_width_bias']=interval(d)
    return s


def calibration(pair,x,mask):
    u=~mask[33:]
    a,b=pair[33:].astype(float).transpose(1,0,2,3)
    err=x[33:]-(a+b)/2
    diff=(a-b)/2
    return dict(free_pixels=int(u.sum()*112),
                sum_squared_error=float(np.square(err).sum(1)[u].sum()),
                sum_squared_spread=float(np.square(diff).sum(1)[u].sum()))


def main(out,data):
    prev=out.parent/'delay-recon-1885012'
    path=prev/'manifest.json'
    fp=out.parent/OLD/'fit.npz'
    if sha256(path)!=MANIFEST or sha256(fp)!=FIT:
        raise ValueError('source change')
    with np.load(fp) as z:
        w=kernels(z['g'],z['v'])['k9']
    manifest=read_json(path)
    identity=digest(manifest)
    names=manifest['ordered_cases']
    if (len(names)!=500 or len(set(names))!=500 or manifest['split']!='val' or
        manifest['test_used'] or set(manifest['cases'])!=set(names)):
        raise ValueError('cohort')
    atomic_json(out/'source.json',dict(manifest=MANIFEST,fit=FIT,order=digest(names),
        k9=w.tolist(),protocol=manifest['protocol'],weights=manifest['checkpoint'],
        coefficients=COEF.tolist(),width=WIDTH,revision=out.name))
    rows=[]
    for i,n in enumerate(names,1):
        case=out/'cases'/f'{i}.json'
        if not case.exists():
            item=manifest['cases'][n]
            if fingerprint(data/'val'/n)!=item['file']:
                raise ValueError('movie identity')
            src=prev/'cases'/Path(n).stem
            f=src/'trajectory.h5'
            receipt=read_json(src/'complete.json')
            if (receipt['identity']!=identity or receipt['case']!=n or
                sha256(f)!=receipt['artifact_sha256']):
                raise ValueError('archive identity')
            x=read_frames(dict(data_root=data),'val',n,item['frames'])[...,0]
            with h5py.File(f,'r') as stream:
                a=stream['online']
                mask=a['mask'][:]
                if (a['posterior'].shape!=(len(x),2,112,112,3) or
                    not np.array_equal(mask[1:],a['selected_next'][:-1])):
                    raise ValueError('time alignment')
                pair=a['posterior'][...,-1]
                m=pair.mean(1)
                y=a['observation'][...,0]
            atomic_json(case,dict(case=i,**analyze(mask,y,m,x,w),**calibration(pair,x,mask)))
        rows.append(read_json(case))
        if i<3 or i%10==0:
            print('EXTERNAL',i,flush=True)
    table(out/'external.csv',rows)
    stat=summarize(rows,w)
    if stat['frames']!=31983:
        raise ValueError(stat['frames'])
    atomic_json(out/'summary.json',stat)
    report_bundle(out,['source.json','external.csv','summary.json'])
    atomic_json(out/'complete.json',dict(cases=len(rows),**read_json(out/'analysis_receipt.json')))
    print('EXTERNAL_OK',len(rows),stat['n'],flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
