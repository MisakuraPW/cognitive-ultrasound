"""Frozen analytical probes of teacher dynamics, no new acquisition policy."""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .belief_cache import TEACHER, fields, kernels, normals
from .belief_evolution import OLD, FIT
from .predict_report import interval, table
from .preparation.common import atomic_json, digest, read_json
from .provenance import sha256
from .student_protocol import frames_for, read_case, report_bundle, verified_teacher


def matrices(w):
    # output j reads input j+d, matching scipy correlate1d with zero padding
    offset = np.arange(112)[None, :] - np.arange(112)[:, None]
    def band(k):
        return np.where(abs(offset) <= 4, k[(offset + 4).clip(0, 8)], 0.)
    def gauss(p):
        return p[0] * np.exp(-.5*(np.arange(-4, 5)/p[1])**2)
    pars = least_squares(lambda p: gauss(p)-w, (.9, 1.3), bounds=(.001, 10)).x
    sym = band((w+w[::-1])/2)
    eig = np.linalg.eigvalsh(sym)
    if eig.min() <= 0 or not 0 < w[4] < 1:
        raise ValueError("invalid covariance or noise scale")
    names = dict(center=np.eye(112)*w[4], k9=band(w), gaussian=band(gauss(pars)),
                 symmetric=sym, joint=sym)
    return names, dict(k9=w.tolist(), gaussian=pars.tolist(), R=1-w[4],
                       min_eig=float(eig.min()), max_eig=float(eig.max()))


def gain(p, idx, joint):
    rows = p[:, idx].T
    if not joint:
        return rows
    # row-vector right-multiply; all 112 depths share the same 14x14 solve
    r = 1 - p[0, 0]
    return np.linalg.solve(rows[:, idx] + r*np.eye(len(idx)), rows)


def spectrum(y):
    z = y.reshape(len(y), -1).astype(float)
    z -= z.mean(axis=0)
    e = np.linalg.eigvalsh(z@z.T)[::-1].clip(min=0)
    if not e.sum():
        return dict(entropy=0., participation=0., d50=0, d90=0, d95=0)
    p = e[e>0]/e.sum()
    return dict(entropy=np.exp(-p@np.log(p)), participation=1/(p@p),
                **{f'd{i}': int(1+np.searchsorted(p.cumsum(), i/100)) for i in (50,90,95)})


def fit(m, x, mask):
    g, v = normals(mask[1:, None]*(x[1:]-m[:-1]), np.diff(m, axis=0))
    return kernels(g, v)['k9']


def evaluate(m, x, mask, p, joint=False):
    one, free = np.empty_like(m[1:]), np.empty_like(m[1:])
    state = m[0]
    for t in range(1,len(m)):
        idx = np.flatnonzero(mask[t])
        g = gain(p, idx, joint)
        y = x[t][:,idx]
        one[t-1] = (y - m[t-1][:,idx])@g
        state = state + (y-state[:,idx])@g
        free[t-1] = state
    delta = np.diff(m, axis=0)
    res = delta-one
    dx = np.diff(x, axis=0)
    def line_mse(r):
        return np.square(r).mean(1)
    u = ~mask[1:]
    loss, base = line_mse(res), line_mse(delta)
    teacher, image = line_mse(free-m[1:]), line_mse(free-x[1:])
    frame = teacher.mean(1)
    tail = slice(2*len(frame)//3, None)
    def align(r):
        return np.mean(r*dx)/max(np.sqrt(np.mean(r*r)*np.mean(dx*dx)),1e-20)
    row = dict(one_mse=loss.mean(), one_u=loss[u].mean(),
               gain=1-loss.mean()/max(1e-20,base.mean()),
               gain_u=1-loss[u].mean()/max(1e-20,base[u].mean()),
               update_cos=align(delta), residual_cos=align(res),
               free_mse=frame.mean(), free_u=teacher[u].mean(),
               late=frame[tail].mean(), last=frame[-1], p95=np.quantile(frame,.95),
               worst=frame.max(), peak=np.max(abs(free)), outside=(abs(free)>1).mean(),
               image_u=image[u].mean(), late_image_u=image[tail][u[tail]].mean(),
               teacher_image_u=line_mse(m[1:]-x[1:])[u].mean())
    if not np.isfinite(list(row.values())).all():
        raise FloatingPointError("unstable recurrence")
    return row


def analyze(a,x,w):
    mask = a['mask']
    if not (mask.sum(1)==14).all() or not np.array_equal(
        x.swapaxes(1,2)[mask].reshape(len(x),14,112), a['measurements']):
        raise ValueError("input alignment")
    f = fields(a)
    m, x = f['mean'].astype(float), x.astype(float)
    cut = len(m)//2
    methods, _ = matrices(w)
    rows = {name:evaluate(m,x,mask,p,name=='joint') for name,p in methods.items()}
    # No transition crosses the split. Coefficients of the second half are diagnostic only.
    wa, wb = [fit(m[s],x[s],mask[s]) for s in (slice(None,cut),slice(cut,None))]
    from scipy.ndimage import correlate1d
    r = mask[cut+1:,None]*(x[cut+1:]-m[cut:-1])
    def loss(k):
        return np.mean((np.diff(m[cut:],axis=0)-correlate1d(r,k,axis=-1,mode='constant'))**2)
    personal = dict(shared=loss(w), personal=loss(wa), improvement=1-loss(wa)/max(loss(w),1e-20),
                    deviation_cos=(wa-w)@(wb-w)/max(1e-20,np.linalg.norm(wa-w)*np.linalg.norm(wb-w)),
                    between_halves=np.linalg.norm(wa-wb), back_to_shared=np.linalg.norm(wb-w))
    for label,k in [('front',wa),('back',wb)]:
        personal.update({label+str(j):float(v) for j,v in enumerate(k)})
    ranks={}
    for label,end in [('all',len(m)),('first64',64)]:
        if len(m)<end:
            continue
        for key,y in [('mean',m[:end]),('delta',np.diff(m[:end],axis=0)),
                      ('absdiff',2*f['spread'][:end]),('score',f['score'][:end])]:
            ranks[label+'_'+key]=spectrum(y)
    return dict(frames=len(m),metrics=rows,personal=personal,ranks=ranks)


def main(out,data):
    root = out.parent/'flow-student-1024-teacher-1937651'
    c = verified_teacher(root)
    fp = out.parent/OLD/'fit.npz'
    if digest(c)!=TEACHER or sha256(fp)!=FIT:
        raise ValueError("source")
    with np.load(fp) as z:
        w = kernels(z['g'],z['v'])['k9']
    names = c['groups']['train'][-128:]
    _, meta = matrices(w)
    atomic_json(out/'source.json',dict(teacher=TEACHER,fit=FIT,order=digest(names),
                                     revision=out.name,**meta))
    cases={}
    for i,name in enumerate(names,897):
        path = out/'cases'/f'{i}.json'
        if not path.exists():
            a = read_case(root,c,data,'train',name)
            atomic_json(path,analyze(a,frames_for(data,'train',name)[...,0],w))
        cases[i]=read_json(path)
        print("EQUATION",i,cases[i]['frames'],flush=True)
    if sum(v['frames'] for v in cases.values())!=23082:
        raise ValueError("count")
    files=['source.json','summary.json']
    summary={}
    for group in ('metrics','personal','ranks'):
        rows=[]
        for i,case in cases.items():
            values=case[group] if group!='personal' else {'individual':case[group]}
            for arm,row in values.items():
                rows.append(dict(case=i,frames=case['frames'],arm=arm,**row))
        files.append(group+'.csv')
        table(out/files[-1],rows)
        for arm in sorted({r['arm'] for r in rows}):
            sub=[r for r in rows if r['arm']==arm]
            summary[arm]={k:interval([r[k] for r in sub]) for k in list(sub[0])[3:]}
    for name in ('joint','symmetric','gaussian','center'):
        summary[name+'_minus_k9']={}
        for k in cases[897]['metrics']['k9']:
            d=np.array([v['metrics'][name][k]-v['metrics']['k9'][k] for v in cases.values()])
            summary[name+'_minus_k9'][k]=dict(**interval(d),lower=int((d<0).sum()))
    atomic_json(out/'summary.json',summary)
    report_bundle(out,files)
    atomic_json(out/'complete.json',read_json(out/'analysis_receipt.json'))
    print("EQUATION_OK",len(cases))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
