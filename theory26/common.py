"""Shared observed summaries and hidden labels. All positions use zero-based indexing."""
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from cognitive_ultrasound.localprobe_data import B,groups,ci,means
from cognitive_ultrasound.field_mechanism import lock,read,write_json,write_rows

# target, observation, shallow window start. The other 2 hidden columns are to the right.
SITES=[(49,48,40),(49,45,40),(49,41,40),(70,69,40),(70,66,40),(70,62,40),
       (26,25,40),(83,82,40),(49,48,20),(49,48,64),(70,69,20),(70,69,64)]
LABELS=['contrast','point','region','spatial','gradient','change','next']
Q=np.array([.01,.05,.1,.25,.5,.75,.9,.95,.99])
MIN=30
ROOT=Path(os.getenv('LAW_ROOT','.'))
DATA=Path(os.getenv('POLAR_DATA','.'))
CACHE=ROOT/'cache'
NCPU=int(os.getenv('SLURM_CPUS_PER_TASK','4'))
SEED=2606

def public(t,r):
    guard=abs(t-r)
    cols=[k for k in B if min(abs(k-t),abs(k-t-2))>=guard and k!=r and k not in range(t,t+3)]
    for k in [9,101,2,109,18,93,7,11]:
        if len(cols)==13:break
        if k not in cols and k!=r and min(abs(k-t),abs(k-t-2))>=guard:cols.append(k)
    assert len(set(cols+[r]))==14 and not set(cols+[r]).intersection(range(t,t+3))
    return cols

def extract(x):
    result=[]
    for t,r,h in SITES:
        col=public(t,r)
        # Operate independently on each polar ray, prior to angular pooling.
        c=(x[:,h:h+12].mean(1)-x[:,h+12:h+24].mean(1))*.5
        w=(1+abs(np.asarray(col)-t))**-2.
        obs=c[:,r]
        common=c[:,col]@(w/w.sum())
        region=x[:,h:h+24,t:t+3].mean((1,2))
        point=x[:,h+12,t]
        grad=(x[:,h+11,t]-x[:,h+12,t])*.5
        result.append(np.stack([obs,common,c[:,t],point,region,c[:,t]-c[:,t+2],grad],1))
    return np.stack(result,1).astype('f')

def one(path):
    return extract(read(path))

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def publish(p,a):
    tmp=p.with_suffix('.part')
    with tmp.open('wb') as f:np.save(f,a,allow_pickle=False)
    os.replace(tmp,p)

def build(split,names,ref):
    paths=[DATA/split/n for n in names[split]]
    n=[]
    arr=np.empty((ref[split]['frames'],len(SITES),7),'f')
    start=0
    with ProcessPoolExecutor(max(1,NCPU-1)) as pool:
        for clip in pool.map(one,paths,chunksize=6):
            n.append(len(clip))
            arr[start:start+len(clip)]=clip
            start+=len(clip)
    assert start==len(arr) and min(n)>=4 and len(n)==ref[split]['videos'] and np.isfinite(arr).all()
    publish(CACHE/(split+'.npy'),arr)
    publish(CACHE/(split+'_n.npy'),np.array(n))
    print(split,len(n),start,flush=True)
    return dict(videos=len(n),frames=start,valid=start-2*len(n),next=start-3*len(n))

def load(split):
    return tuple(np.load(CACHE/(split+k+'.npy'),mmap_mode='r') for k in ('','_n'))

def rows(data,s,label='contrast'):
    a,n=data
    future=label=='next'
    size=n-2-int(future)
    i=np.repeat(np.arange(len(n)),size)
    u=np.arange(len(i))+(i+1)*2+int(future)*i
    x=a[:,s]
    z=np.stack([x[u-1,0],x[u-1,0]-x[u-2,0],x[u,0],x[u,1]],1)
    if label=='change':
        y=x[u,2]-x[u-1,2]
        old=x[u-1,2]-x[u-2,2]
    elif future:y,old=x[u+1,2],x[u,2]
    else:
        k=2+LABELS.index(label)
        y,old=x[u,k],x[u-1,k]
    return z,i,1./size[i],old,y

def cuts(z):
    return np.r_[np.median(z[:,:2],0),np.quantile(z[:,2],[1/3,2/3]),np.median(z[:,3])]

def event(z,c,plus):
    g,j=groups(z,c[:4])
    return (g*2+(z[:,3]>c[4]) if plus else g),j

def protocol(stage,split):
    manifest=json.loads((CACHE/'ready.json').read_text())
    assert manifest['rev']==os.environ['LAW_SHA']
    for s in ('train',split):
        for suffix in ('.npy','_n.npy'):
            file=s+suffix
            assert digest(CACHE/file)==manifest['files'][file]
    p=ROOT/stage
    p.mkdir(exist_ok=True)
    if split=='val':write_json(p/'frozen.json',manifest)
    else:
        assert (p/'val.ok').exists() and json.loads((p/'frozen.json').read_text())==manifest
    return p,manifest

def support(i,w):
    mass=np.bincount(i,weights=w)
    n=int((mass>0).sum())
    eff=float(mass.sum()**2/np.sum(mass**2)) if n else 0.
    return dict(videos=n,frames=len(i),effective=eff,low=n<MIN or eff<MIN,
                max_weight=float(mass.max()/mass.sum()) if n else 0.)

def pack(p,**arrays):
    t=p.with_suffix('.tmp')
    with t.open('wb') as f:np.savez_compressed(f,**arrays)
    os.replace(t,p)

def complete(p,summary):
    write_json(p/'complete.json',summary)
    print('DONE',p,flush=True)

def prepare():
    CACHE.mkdir(parents=True,exist_ok=True)
    names,ref,sha=lock()
    spec=dict(split=sha,rev=os.environ['LAW_SHA'],sites=SITES,labels=LABELS,
              public=[public(t,r) for t,r,h in SITES],min_videos=MIN,seed=SEED,
              weighting='one unit per video over eligible times, then condition',
              timing='2..N-1, next excludes last; zero based',definitions='see theory26/README.md')
    coverage={}
    for s in ['train','val']:
        coverage[s]=build(s,names,ref)
    train=load('train')
    spec['cuts']=[cuts(rows(train,s)[0]).tolist() for s in range(len(SITES))]
    write_json(CACHE/'extraction_lock.json',spec)
    # Blind extraction only; test labels are not opened by the analyses until validation finishes.
    coverage['test']=build('test',names,ref)
    spec['coverage']=coverage
    spec['files']={p.name:digest(p) for p in CACHE.glob('*.npy')}
    write_json(CACHE/'ready.json',spec)

if __name__=='__main__':prepare()
