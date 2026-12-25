"""Exact weighted empirical W2 squared, without value bins or quantile quadrature."""
from common import *

class Law:
    def __init__(self,v,w):
        ix=v.argsort()
        self.x=v[ix].astype(float)
        self.w=w[ix]/w.sum()
        self.p=self.w.cumsum()
        self.p[-1]=1.
        self.mean=float(self.x@self.w)
        self.sd=float(np.sqrt(((self.x-self.mean)**2)@self.w))
    def q(self,u):return self.x[np.searchsorted(self.p,u)]
    def cdf(self,z):return np.r_[0,self.p][np.searchsorted(self.x,z,'right')]
    def crps(self,y):
        j=np.searchsorted(self.x,y,'right')
        m=np.r_[0,(self.x*self.w).cumsum()]
        cross=np.sum(self.w*(self.x*(self.p-self.w)-m[:-1]))
        return y*(2*np.r_[0,self.p][j]-1)+m[-1]-2*m[j]-cross

def delta(a,b):
    u=np.sort(np.r_[0.,a.p,b.p])
    w=np.diff(u)
    v=(u[:-1]+u[1:])*.5
    x,y=a.q(v),b.q(v)
    total=float(w@((x-y)**2))
    loc=(b.mean-a.mean)**2
    scale=(b.sd-a.sd)**2
    std=float(w@(((x-a.mean)/a.sd-(y-b.mean)/b.sd)**2)) if min(a.sd,b.sd)>1.e-12 else None
    shape=a.sd*b.sd*std if std is not None else 0.
    assert abs(total-loc-scale-shape)<2.e-8
    return dict(w2=total,location=loc,scale=scale,shape=shape,standardized=std,
                mean_shift=b.mean-a.mean,sd_shift=b.sd-a.sd,expands=b.sd>a.sd,
                before_mean=a.mean,after_mean=b.mean,before_sd=a.sd,after_sd=b.sd,
                p0=float(b.cdf(0)-a.cdf(0)))

def laws(v,w,g,k):
    return {int(a):Law(v[g==a],w[g==a]) for a in range(k) if (g==a).any()}

def describe(tr,ev,s,label,plus,c,split,dest):
    key=f's{s:02}_{label}_b{int(plus)}'
    path=dest/key
    path.mkdir(exist_ok=True)
    z,i,w,x,y=rows(tr,s,label)
    g,j=event(z,c,plus)
    k=8 if plus else 4
    f=[laws(x,w,g,k),laws(y,w,g,k),laws(y,w,3*g+j,k*3)]
    # CDF display thresholds are learned from training targets. They never feed G or J.
    grid=np.unique(np.r_[0,np.quantile(y,np.linspace(.002,.998,81))])
    logs=[]
    profiles=[]
    def store(tag,idx,weights,gg,jj,F):
        stats={}
        for h in range(k):
            a=gg==h
            for r in [-1,0,1,2]:
                b=a if r==-1 else a&(jj==r)
                meta=support(idx[b],weights[b])
                item=dict(fold=tag,g=h,j=r,mass=float(weights[b].sum()/weights.sum()),
                    p_j=float(weights[b].sum()/weights[a].sum()) if a.any() else None,**meta)
                logs.append(item)
                if not b.any():continue
                L=F[0][h] if r==-1 else F[1][h]
                R=F[1][h] if r==-1 else F[2][3*h+r]
                D=delta(L,R)
                item.update(D)
                if r>=0:item['old_to_plus']=delta(F[0][h],R)
                stats[h,r]=D
                profiles.append((tag,h,r,L.q(Q),R.q(Q),L.cdf(grid),R.cdf(grid)))
                if tag!='train':
                    P=f[1][h] if r<0 else f[2].get(h*3+r)
                    if P is not None:
                        item['endpoint_drift']=delta(P,R)
                        source=f[0][h] if r<0 else f[1][h]
                        item['response_drift_q9']=float(np.mean(((R.q(Q)-L.q(Q))-(P.q(Q)-source.q(Q)))**2))
                        item['expansion_flip']=bool(D['expands']!=(P.sd>source.sd))
            if a.any():
                mix=sum(weights[a&(jj==r)].sum()/weights[a].sum()*F[2][3*h+r].cdf(grid)
                        for r in range(3) if 3*h+r in F[2])
                assert np.max(abs(mix-F[1][h].cdf(grid)))<1.e-8
        return stats
    frozen=store('train',i,w,g,j,f)
    z,i,w,x,y=rows(ev,s,label)
    g,j=event(z,c,plus)
    hold=[laws(x,w,g,k),laws(y,w,g,k),laws(y,w,3*g+j,k*3)]
    empirical=store(split,i,w,g,j,hold)
    scores=np.empty((3,len(i)))
    fallback=0
    component=np.zeros((5,len(i)))
    for h in np.unique(g):
        sel=g==h
        # All history-only forecast laws use every J in that G.
        for a in [0,1]:scores[a,sel]=f[a][h].crps(y[sel])
        for r in range(3):
            b=sel&(j==r)
            if not b.any():continue
            p=f[2].get(3*h+r)
            if p is None:
                fallback+=int(b.sum())
                scores[2,b]=scores[1,b]
            else:
                scores[2,b]=p.crps(y[b])
                d=frozen[h,r]
                component[:,b]=np.array([d[t] for t in ['w2','location','scale','shape','expands']])[:,None]
    old,prior,post=[means(v,i) for v in scores]
    per=dict(old=old,prior=prior,posterior=post,temporal_gain=old-prior,reading_gain=prior-post)
    for name,v in zip(['w2','location','scale','shape','expands'],component):
        per['train_'+name]=means(v,i)
    per['location_minus_shape']=per['train_location']-per['train_shape']
    per['scale_minus_shape']=per['train_scale']-per['train_shape']
    assert np.allclose(per['train_w2'],sum(per['train_'+k] for k in ('location','scale','shape')),atol=2.e-8)
    def average(r,stats):
        sel=[v for v in logs if v['fold']==r and v['j']>=0 and v['frames']]
        return {t:sum(v['mass']*stats[v['g'],v['j']][t] for v in sel)
                for t in ('w2','location','scale','shape','expands')}
    result=dict(key=key,site=s,label=label,public=plus,fold=split,videos=len(old),frames=len(i),
            fallback_frames=fallback,paired_video={k:ci(v) for k,v in per.items()},
            train=average('train',frozen),empirical=average(split,empirical),
            train_support_low=sum(v['low'] for v in logs if v['fold']=='train'),
            hold_support_low=sum(v['low'] for v in logs if v['fold']==split))
    write_json(path/'events.json',logs)
    pack(path/'raw.npz',**per,grid=grid,probabilities=Q,group=np.array([v[1:3] for v in profiles]),
        fold=np.array([v[0] for v in profiles]),q_before=np.stack([v[3] for v in profiles]),
        q_after=np.stack([v[4] for v in profiles]),cdf_before=np.stack([v[5] for v in profiles]),
        cdf_after=np.stack([v[6] for v in profiles]),counts=np.bincount(i*3*k+g*3+j,
        minlength=len(old)*3*k).reshape(len(old),k,3))
    return result

def task(args):
    s,label,plus,c,split,path=args
    return describe(load('train'),load(split),s,label,plus,c,split,path)

def run():
    for split in ('val','test'):
        p,m=protocol('e2',split)
        dest=p/split
        dest.mkdir(exist_ok=True)
        jobs=[(s,t,b,c,split,dest) for s,c in enumerate(m['cuts']) for t in LABELS for b in (False,True)]
        with ProcessPoolExecutor(NCPU) as pool:
            results=[]
            for r in pool.map(task,jobs):
                results.append(r)
                print(split,r['key'],r['videos'],r['frames'],flush=True)
        write_json(dest/'summary.json',results)
        write_json(p/(split+'.ok'),dict(n=len(results),sha=digest(dest/'summary.json')))
    complete(p,dict(rev=m['rev'],coverage=m['coverage'],per_fold=len(results)))

if __name__=='__main__':run()
