"""Mechanism figure inputs. Frozen E7 readouts, exact reproduction guard, no task learning."""
import sys,os,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .events import (features, Events, CENTERS, DEPTHS, vmean, plan, stable_boot, predict,
                     interp_fit, write_json, write_rows, by_video, summary)
from .paired import decoders, residuals, train_decisions

def cues(x,scale):
    """Add a single scalar to the same older context in each of three regressions."""
    a,b,c=np.split(x,3,axis=1)
    def contrast(q):
        return np.abs(q[:,:2]).mean(1)-np.abs(q[:,2:]).mean(1)
    return [contrast(c),contrast(c-b),contrast((c-b-scale[0])/scale[1])]

def extra_terms(e,fold,d,k,m):
    use=fold!=k
    l=residuals(e,d,k)[use,:,1]
    h=e.hist[use]; w=e.w[use]
    xc=features(h,m['fit'])[0]
    y=(l[:,1]-l[:,0])[:,None]
    return [interp_fit(np.column_stack([xc,u]),y,w) for u in cues(h,m['fit'])]

def decompose(e,m,extra,y):
    x,xj,j,_=features(e.hist,m['fit'])
    a=predict(x,m['past'])[:,1]
    b=predict(np.column_stack((x,xj)),m['latest'])[:,1]
    actions=[a>0,b>0]
    d=y[:,1]-y[:,0]
    data={'past':np.where(a>0,y[:,0],y[:,1]),'latest':np.where(b>0,y[:,0],y[:,1])}
    for k,u,name in zip(extra,cues(e.hist,m['fit']),('amplitude','innovation','standard')):
        p=predict(np.column_stack([x,u]),k)[:,0]
        data[name]=np.where(p>0,y[:,0],y[:,1])
    for u,v,key in [(1,1,'aa'),(1,0,'ab'),(0,1,'ba'),(0,0,'bb')]:
        event=(actions[0]==u)&(actions[1]==v)
        data[key]=event
        data[key+'_local']=event*d
        data[key+'_pred']=event*b
    ix=np.searchsorted(m['cuts'][:,1],b,side='right')
    for i in range(10):
        key='q'+str(i)
        event=ix==i
        data[key]=event
        data[key+'_local']=event*d
        data[key+'_pred']=event*b
    arr,names=by_video(data,e.video)
    return arr,names,(a,b,j)

def single(item):
    root,out,wide,p,band=item
    cfg=plan(p,wide)
    e=Events.read('train',band,cfg)
    f=np.arange(len(e.lengths))%2
    np.random.default_rng(2701).shuffle(f)
    fold=f[e.video]
    d=decoders(e,fold)
    values={'val':[],'test':[]}
    for k in range(2):
        m=train_decisions(e,fold,d,k)
        aux=extra_terms(e,fold,d,k,m)
        for s in values:
            ev=Events.read(s,band,cfg)
            l=residuals(ev,d,k)[:,:,1]
            z,n,seq=decompose(ev,m,aux,l)
            values[s].append(z)
            if s=='val' and p==37 and band==1 and k==0:
                a,b,j=seq
                n0=int(ev.lengths[0]-4)
                story=[dict(t=int(ev.t[i]),older=float(a[i]),updated=float(b[i]),innovation=float(j[i]),
                         loss_a=float(l[i,0]),loss_b=float(l[i,1])) for i in range(n0)]
                write_rows(out/('sequence'+str(int(wide))+'.csv'),story)
    code='p%d_d%d'%(p,DEPTHS[band])
    path=root/('e7wide' if wide else 'e7')/(code+'.npz')
    archive=np.load(path)
    nn=archive['names'].tolist()
    z={s:np.mean(v,axis=0) for s,v in values.items()}
    for s,rows in z.items():
        prior=archive[s+'_now']
        for key,baseline in [('past','past'),('latest','latest'),('standard','innovation')]:
            if not np.allclose(rows[:,n.index(key)],prior[:,nn.index(baseline)],rtol=1e-8,atol=1e-10):
                raise ValueError(('replay mismatch',code,key))
        if not np.allclose(rows[:,n.index('past')]-rows[:,n.index('latest')],
                         rows[:,n.index('ba_local')]-rows[:,n.index('ab_local')]):
            raise ValueError('switch accounting')
    print('checked',wide,code,flush=True)
    return z,n

def get_bins(v,n,keys):
    bins=[]
    for key in keys:
        cnt=v[:,n.index(key)]
        actual=v[:,n.index(key+'_local')]; predicted=v[:,n.index(key+'_pred')]
        if cnt.sum()==0:raise ValueError('empty support')
        ci=stable_boot(actual)/np.maximum(stable_boot(cnt),1e-10)
        bins.append(dict(label=key,mass=float(cnt.mean()),observed=float(actual.sum()/cnt.sum()),
                    predicted=float(predicted.sum()/cnt.sum()),lower=float(np.quantile(ci,.025)),upper=float(np.quantile(ci,.975))))
    return bins

def run(out):
    start=time.time()
    root=Path(os.environ['M27_ROOT'])
    ans={}
    for wide in (False,True):
        stem='e7wide' if wide else 'e7'
        with ProcessPoolExecutor(max_workers=3) as pool:
            parts=list(pool.map(single,[(root,out,wide,p,b) for p in CENTERS for b in range(3)]))
        n=parts[0][1]
        for s in ('val','test'):
            v=np.mean([d[s] for d,_ in parts],axis=0)
            cases=get_bins(v,n,['aa','ab','ba','bb'])
            bins=get_bins(v,n,['q'+str(i) for i in range(10)])
            cues=summary(v[:,:5],n[:5],None,[('past',q) for q in n[1:5]])
            ans[stem+'_'+s]=dict(switches=cases,calibration=bins,cues=cues)
    for stem in ('e8r','e8wide'):
        diag=[]
        for f in sorted((root/stem).glob('p*_d*.json')):
            z=json.loads(f.read_text())
            for row in z['now_fit']:
                diag.append((row['minimum'],row['max_err'],row.get('old_groups_pooled',[])))
        if len(diag)!=18:raise ValueError('missing rank checks')
        ans[stem]=dict(min_support=min(z[0] for z in diag),max_drift=max(z[1] for z in diag),
            merged=sum(len(z[2]) for z in diag))
    ans['seconds']=time.time()-start
    ans['revision']=os.environ['M27_REV']
    write_json(out/'ok.json',ans)
    print('done',ans['seconds'],flush=True)

if __name__=='__main__':run(Path(sys.argv[2]))
