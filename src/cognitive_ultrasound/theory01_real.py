"""E1: held-out, two-lag coarsened conditional moments, no learned policy."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from .localprobe_data import A, B, extract, lock, read, write_json
from .field_mechanism import write_rows, seed_of

DEPTH = (40,16,72)
SITES = ((49,48),(70,69),(49,45),(70,75),(49,34),(70,91))
STAT = ('mean','positive','second')
OUT = ('pause','context13','plus14')
COL = sorted(set(A+[47,51,68,72,50,71]))
IX = {c:i for i,c in enumerate(COL)}
COMMON = [IX[c] for c in B]


def features(x):
    a = np.stack([.5*(x[:,d:d+12,COL].mean(1)-x[:,d+12:d+24,COL].mean(1))
                  for d in DEPTH],1)
    # Check consistency of the signed contrast with the registered probe.
    np.testing.assert_allclose(a[:,0,[IX[c] for c in A]],extract(x),atol=2e-7,rtol=0)
    return a


def worker(p):
    return features(read(p))


def digest(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()


def load(root,split,names,expected,archive):
    p=archive/(split+'.npz')
    receipt=json.loads((archive/'ready.json').read_text())
    if digest(p)!=receipt[p.name]:
        raise ValueError('archive checksum')
    with np.load(p) as old:
        n=old['n']
        ref=old['x']
    assert len(n)==len(names) and n.sum()==expected and n.min()>=4
    out=np.empty((expected,len(DEPTH),len(COL)),np.float32)
    offset=0
    with ProcessPoolExecutor(7) as pool:
        for i,a in enumerate(pool.map(worker,[root/split/name for name in names],chunksize=4)):
            assert len(a)==n[i]
            out[offset:offset+len(a)]=a
            offset+=len(a)
    np.testing.assert_allclose(out[:,0,[IX[c] for c in A]],ref,atol=2e-7,rtol=0)
    return out,n,receipt[p.name]


def streams(n):
    start=np.r_[0,n.cumsum()[:-1]]
    vid=np.repeat(np.arange(len(n)),n-2)
    t=np.arange(len(vid))+2*(vid+1)
    assert (t[np.cumsum(n-2)-1]==n.cumsum()-1).all()
    return start,vid,t


def history(a,n,stream,u,c,kind,seed):
    start,i,t=stream
    static=kind.startswith('static')
    random=kind.endswith('random')
    if random:
        # Past 14th line drawn independently of all pixel values; current
        # probe is forced to the same c for both random histories.
        candidates=[IX[u+j] for j in (-2,-1,1,2)]
        assert not set(candidates)&set(COMMON)
        pos=np.random.default_rng(seed).choice(candidates,len(a))
        h=pos[t-1]
        l=pos[t-2]
    else:
        h=l=IX[c]
    now=start[i] if static else t
    prev=now if static else t-1
    prev2=now if static else t-2
    v=a[prev,h]
    z=a[now,COMMON[0]].astype(float)
    for j in COMMON[1:]:
        z+=a[now,j]
    return (v,v-a[prev2,l],a[now,IX[c]],z/13),a[prev,IX[u]],a[now,IX[u]]


def codes(obs,cuts):
    v,d,j,z=obs
    g=2*(v>cuts[0]).astype(int)+(d>cuts[1])
    b=2*g+(z>cuts[4])
    return g,b,3*b+np.searchsorted(cuts[2:4],j),3*g+np.searchsorted(cuts[2:4],j)


def transform(y):
    return np.stack((y,y>0,y*y),1).astype(float)


def table(idx,y,vid,w,k):
    count=np.bincount(idx,minlength=k)
    den=np.bincount(idx,w,minlength=k)
    pair=vid*k+idx
    support=(np.bincount(pair,minlength=(vid[-1]+1)*k).reshape(-1,k)>0).sum(0)
    def avg(z):
        return np.stack([np.bincount(idx,w*a,minlength=k)/np.maximum(den,1e-30)
                         for a in z.T],1)
    m=avg(y)
    return dict(count=count,support=support,weight=den,m=m,var=avg(y*y)-m*m)


def fit(samples,vid,n,cuts=None):
    obs,old,new=samples
    if cuts is None:
        cuts=[np.median(obs[0]),np.median(obs[1]),*np.quantile(obs[2],[1/3,2/3])]
    cuts=np.r_[cuts,np.median(obs[3])]
    g,b,j,l=codes(obs,cuts)
    w=1/(n[vid]-2)
    y=transform(new)
    return dict(cuts=cuts,old=table(g,transform(old),vid,w,4),
                pause=table(g,y,vid,w,4),context13=table(b,y,vid,w,8),
                plus14=table(j,y,vid,w,24),alone=table(l,y,vid,w,12))


def evaluate(samples,ref,vid,n):
    obs,old,new=samples
    g,b,j,l=codes(obs,ref['cuts'])
    idx=dict(pause=g,context13=b,plus14=j,alone=l)
    out={}
    def avg(z):
        return np.bincount(vid,z)/(n-2)
    def save(prefix,**terms):
        for k,x in terms.items():
            out[prefix+k]=avg(x)
    for arm,k in idx.items():
        support=ref[arm]['support'][k]
        save(arm+'_',weak=support<30,empty=support==0)
        if (support==0).any():
            raise ValueError('unseen training cell '+arm)
    for h,name in enumerate(STAT):
        y=transform(new)[:,h]
        motion=y-transform(old)[:,h]
        pre=ref['pause']['m'][g,h]
        D=pre-ref['old']['m'][g,h]
        prefix=name+'_'
        save(prefix,D2=D*D,motion2=motion**2,D_motion=D*motion,
             motion_gap=(motion-D)**2,D_bias=D-motion)
        for arm,k in idx.items():
            post=ref[arm]['m'][k,h]
            U=post-pre
            drop=ref['pause']['var'][g,h]-ref[arm]['var'][k,h]
            gain=(y-pre)**2-(y-post)**2
            save(prefix+arm+'_',U=U,U2=U*U,cross=2*D*U,total=(D+U)**2,
                 U_motion=U*motion,mse=(y-post)**2,gain=gain,
                 gain_gap=gain-U*U,var_drop=drop,var_gap=drop-U*U,
                 var_up=drop < -1e-12,abs_single_gap=abs(drop-U*U))
        before=ref['context13']['m'][b,h]
        after=ref['plus14']['m'][j,h]
        last=after-before
        save(prefix+'extra_',U2=last*last,gain=(y-before)**2-(y-after)**2,
             cross=2*(before-pre)*last)
        # When H rolls forward it drops old evidence and rebins the rest.
        # Never compare two windows on opposite sides of a clip boundary.
        ok=vid[1:]==vid[:-1]
        gap=(ref['old']['m'][g[1:],h]-after[:-1])[ok]
        out[prefix+'rolling_gap2']=np.bincount(vid[1:][ok],gap**2)/(n-3)
    return out,ref['plus14']['m'][j]


def summary(key,out,draws,rows):
    fields=list(out)
    a=np.stack(list(out.values()),1)
    assert np.isfinite(a).all()
    ci=np.quantile(draws@a,[.025,.975],axis=0)
    for k,v,m,lo,hi in zip(fields,a.T,a.mean(0),*ci):
        rows.append(dict(case=key,metric=k,videos=len(v),mean=m,lo=lo,hi=hi,
                         q05=np.quantile(v,.05),q95=np.quantile(v,.95),positive=int((v>0).sum())))
    return a,fields


def main(root,archive):
    names,stats,sha=lock()
    assert digest(archive/'locked.json')==json.loads((archive/'ready.json').read_text())['locked.json']
    orig=json.loads((archive/'locked.json').read_text())
    assert orig['split']==sha and orig['B']==B
    refs={}
    meta=dict(split=sha,localprobe={},depth=DEPTH,sites=SITES,seed=811,low_support=30)
    plans=[]
    for dep in DEPTH:
        for u,c in SITES:
            kinds=['dynamic','static']+(['dynamic_random','static_random'] if u-c==1 else [])
            plans.extend((dep,u,c,k) for k in kinds)
    for split in ('train','val','test'):
        a,n,sig=load(root,split,names[split],stats[split]['frames'],archive)
        meta['localprobe'][split]=dict(sha256=sig,videos=len(n),frames=int(n.sum()),windows=int(n.sum()-2*len(n)))
        print(split,meta['localprobe'][split],flush=True)
        stream=streams(n)
        vid=stream[1]
        rows=[]; cells=[]; cases={'frames':n}
        if split!='train':
            rng=np.random.default_rng(811)
            draws=rng.multinomial(len(n),np.full(len(n),1/len(n)),size=2000)/len(n)
        for dep,u,c,kind in plans:
            x=a[:,DEPTH.index(dep)]
            key=f'd{dep}_u{u}_c{c}_{kind}'
            prev=None
            for seed in ([811,1927] if kind.endswith('random') else [811]):
                data=history(x,n,stream,u,c,kind,seed_of(split,seed))
                if split=='train':
                    cuts=None
                    if dep==40 and kind=='dynamic' and c in (48,69,45,75):
                        tag=('main' if c in (48,69) else 'guard')+str(int(u==70))
                        cuts=orig['train'][tag]['cuts']
                    refs[key]=fit(data,vid,n,cuts)
                    break
                ref=refs[key]
                out,pred=evaluate(data,ref,vid,n)
                if kind.endswith('random'):
                    # The earlier forced probe need not be the actual random line.
                    for name in STAT:
                        del out[name+'_rolling_gap2']
                tag=key+'_'+str(seed)
                for arm,k in zip((*OUT,'alone'),codes(data[0],ref['cuts'])):
                    for j,s in enumerate(ref[arm]['support']):
                        sub=vid[k==j]
                        nv=len(np.unique(sub))
                        cells.append(dict(case=tag,arm=arm,cell=j,train_videos=s,
                            frames=len(sub),videos=nv,weak=int(min(s,nv)<30)))
                if prev is not None:
                    for h,name in enumerate(STAT):
                        out[name+'_between_histories2']=np.bincount(vid,(prev[:,h]-pred[:,h])**2)/(n-2)
                prev=pred
                cases[tag],fields=summary(tag,out,draws,rows)
                cases[tag+'_columns']=np.array(fields)
                if kind.startswith('static'):
                    other=tag.replace('static','dynamic')
                    common=[j for j,k in enumerate(fields) if not k.endswith(('weak','empty'))]
                    summary('dynamic_minus_'+tag,{fields[j]:cases[other][:,j]-cases[tag][:,j]
                                                   for j in common},draws,rows)
            del data
        if split=='train':
            write_json(Path('frozen.json'),json.loads(json.dumps(refs,default=lambda x:x.tolist())))
            meta['fit']=digest(Path('frozen.json'))
        else:
            assert digest(Path('frozen.json'))==meta['fit']
            np.savez_compressed(split+'.npz',**cases)
            write_rows(Path(split+'.csv'),rows)
            write_rows(Path(split+'_cells.csv'),cells)
        del a,x
    write_json(Path('source.json'),meta)
    print('REAL_OK',flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
