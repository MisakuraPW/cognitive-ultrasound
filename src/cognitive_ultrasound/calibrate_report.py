"""Locked 32-train/32-val analytical calibration, JAX replay and paired report."""
import sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
from .belief_lock import locked, bind, WEIGHT, TEACHER
from .belief_equation import FIT, OLD, kernels
from .cross_lock import read, fetch, artifact, commit_array, plan
from .preparation.common import atomic_json, read_json, digest
from .provenance import sha256
from .speedbench import fingerprint, measurements
from .predict_report import interval,table
from .student_protocol import report_bundle

PREVIOUS='flow-student-belief-memory-1976135'
REV='7e651f2ec8750d9440fa0f18eb7531ae65d49caa'


def solve_coefficients(g):
    h,v=g[:2,:2],g[:2,2]
    L=np.linalg.cholesky(h)
    unconstrained=np.linalg.solve(h,v)
    # Cholesky converts the same quadratic objective to 2-row bounded LS.
    fit=lsq_linear(L.T,np.linalg.solve(L,v),bounds=(0.,1.5),method='bvls')
    if not fit.success or not np.isfinite(g).all():
        raise ValueError('invalid normal equations')
    return dict(unbounded=unconstrained.tolist(),bounded=fit.x.tolist(),condition=float(np.linalg.cond(h)))


def setup(out,data):
    parent,base,c,v=locked(out,data)
    old=out.parent/PREVIOUS
    info=read_json(old/'model_run.json')
    _,_,names=plan()
    if (info['names']!=names[-32:] or info['seed']!=c['seed'] or info['teacher']!=TEACHER
        or info['revision']!=REV or info['f0']!=WEIGHT or info['official']!=c['official']
        or info['precision']!='fp32' or info['cap']!=64 or info['backend_noise']!='online'
        or any(info['files'][n]!=fingerprint(data/'val'/n) for n in info['names'])
        or set(info['names']) & set(c['groups']['train']+c['groups']['test']+v['cases'])):
        raise ValueError('unverified B')
    fp=out.parent/OLD/'fit.npz'
    if sha256(fp)!=FIT:
        raise ValueError("K9 fit mismatch")
    with np.load(fp) as z:
        w=kernels(z['g'],z['v'])['k9']
    bind(out,dict(train=digest(c['groups']['train'][:32]),val=info['order'],kernel=w.tolist(),
                  f0=WEIGHT,teacher=TEACHER,B=digest(info),bounds=[0.,1.5],
                  revision=(out/'revision.txt').read_text().strip()))
    return parent,base,c,info,w


def references(out,data,info,n):
    x,cold,src=read(out.parent/PREVIOUS,data,n,info)
    return x,cold,digest([src,read_json(out/'model_run.json')])


def summary(rows):
    ans={}
    for arm in sorted({r['arm'] for r in rows}):
        items=[r for r in rows if r['arm']==arm]
        stats={}
        for k in sorted(set().union(*(r.keys() for r in items))-{'case','arm','seed'}):
            by={}
            for r in items:
                if k in r and r[k] is not None:
                    by.setdefault(r['case'],[]).append(r[k])
            expected=1 if arm.startswith('casl/') else 2
            vals=[np.mean(x) for x in by.values() if len(x)==expected]
            if vals:
                stats[k]=dict(**interval(vals),negative=int((np.array(vals)<0).sum()))
        ans[arm]=stats
    return ans


def compare(x,results):
    ref=results['reference']
    if not np.array_equal(ref['keys'],results['auto']['keys']):
        raise ValueError('mismatched replay noises')
    free=~(ref['masks']|results['auto']['masks'])
    ans={}
    for k,r in results.items():
        tmp=[]
        for t in range(1,len(x)):
            row=measurements(x[t],r['images'][t],np.broadcast_to(r['masks'][t][None,:,None],x[t].shape))
            row['common_mae']=abs(x[t]-r['images'][t])[:,free[t]].mean()
            tmp.append(row)
        ans[k]={j:float(np.mean([q[j] for q in tmp])) for j in tmp[0]}
        ans[k]['late_psnr']=float(np.mean([q['psnr'] for q in tmp[-16:]]))
    for k,v in ans.items():
        yield dict(arm='casl/'+k,seed='online',**v,**{'d_'+j:u-ans['reference'][j] for j,u in v.items()})


def main(out,data,checkpoint):
    from .cross_casl import replay
    from .hybrid_casl import Official
    _,_,_,info,_=setup(out,data)
    old=out.parent/PREVIOUS
    if ({p.relative_to(checkpoint).as_posix():sha256(p) for p in checkpoint.rglob('*') if p.is_file()}
        !=info['official'] or read_json(old/'complete.json')['cases']!=32):
        raise ValueError('invalid weights or previous experiment')
    fit=read_json(out/'coefficients.json')
    rows=[]
    reused=0
    engine=Official(checkpoint)
    gpu=engine.jax.devices()[0].device_kind
    for i,n in enumerate(info['names']):
        x,a,src=references(out,data,info,n)
        path=artifact(out,'fm',n)
        fm=fetch(path,digest([src,fit]))
        rows.extend(dict(case=i,**r) for r in read_json(path.with_suffix('.json'))['rows'])
        oldfm=artifact(old,'fm',n)
        oldsrc=digest([info,n,sha256(artifact(old,'cold',n))])
        orig=fetch(oldfm,oldsrc)
        oldenv=read_json(old/('back_pilot.json' if i<2 else 'back_rest.json'))
        same=(np.array_equal(fm['online_reference'],orig['m112_d112']) and
              oldenv['device']==gpu and oldenv['jax']==engine.jax.__version__ and oldenv['fp32']=='highest')
        results={}
        for key in ('reference','auto'):
            mask=fm['online_'+key]
            if key=='reference' and same:
                r=fetch(artifact(old,'m112_d112',n),digest([oldsrc,sha256(oldfm),'m112_d112']))
                reused+=1
            else:
                rid=digest([src,sha256(path),key])
                dest=artifact(out,key,n)
                r=fetch(dest,rid)
                if r is None:
                    start=time.monotonic()
                    r=replay(engine,x,a,mask)
                    commit_array(dest,r,source=rid,seconds=time.monotonic()-start)
            if not np.array_equal(r['masks'],mask) or not np.array_equal(r['images'][0],a['prediction']):
                raise ValueError('wrong evidence')
            results[key]=r
        rows.extend(dict(case=i,**r) for r in compare(x,results))
        print('CALIBRATE_BACK',i+1,'reused',reused,flush=True)
    if len(rows)!=320:
        raise ValueError('incomplete')
    table(out/'cases.csv',rows)
    atomic_json(out/'summary.json',summary(rows))
    atomic_json(out/'backend.json',dict(gpu=gpu,reused=reused,reference=PREVIOUS))
    report_bundle(out,['torch.json','model_run.json','backend.json','revision.txt','coefficients.json',
                       'summary.json','cases.csv'])
    atomic_json(out/'complete.json',dict(cases=len(info['names']),rows=len(rows),**read_json(out/'analysis_receipt.json')))
    print('CALIBRATE_OK',reused,flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
