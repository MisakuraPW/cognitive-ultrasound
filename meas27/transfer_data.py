"""Real pre-beamformed and multicoil replay caches. No teacher and no test-set normalization."""
import hashlib, json, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import h5py
from .inputs import public_files, mri_meta, write_json

H_RF=160
H_MR=128
RF_K=18
ACS=10
def rf_z(x):
    return np.clip(np.log1p(x)/np.log(8193.),0.,1.).astype(np.float32)

def reduce_axis(x,h):
    """Area-average the readout dimension only (second from last)."""
    n=x.shape[-2]
    if h==n:return x
    if n<h:raise ValueError((n,h))
    edges=np.linspace(0,n,h+1)
    b=edges.astype(int)
    total=np.cumsum(x,axis=-2,dtype=np.complex64 if np.iscomplexobj(x) else np.float32)
    val=total[...,np.maximum(0,b-1),:]
    val[...,0,:]=0
    val+=x[...,np.minimum(b,n-1),:]*(edges-b).astype('f')[:,None]
    return np.diff(val,axis=-2)*(h/n)

def raw_features(raw,nz=652):
    # Angular permutation equivariant. A feature at j reads only the 64 Rx channels
    # and axial samples in transmission j. No adjacent transmit or DAS is used.
    a=raw[:,:nz, :,0]+1j*raw[:,:nz,:,1]
    env=np.abs(a)
    inco=env.mean(-1); coh=np.abs(a.mean(-1))
    inner=np.abs(a[...,24:40].mean(-1))
    sub=np.abs(a.reshape(*a.shape[:2],8,8).mean(-1)).mean(-1)
    coherence=coh/(1+inco)
    dif=np.abs(a[:,:,1:]-a[:,:,:-1]).mean(-1)
    features=[rf_z(x) for x in (inco,coh,inner,sub,dif)]+[coherence]
    return reduce_axis(np.stack(features).transpose(0,2,1),H_RF).clip(0,1)

def unpack_rf(path,dst):
    code=path.stem
    with h5py.File(path,'r') as f:
        data=f['tracks/track_0/data']
        raw=data['raw_data']; im=data['beamformed_data/values']
        n,nz,w,_=im.shape
        if w!=140 or nz!=652 or raw.shape!=(n,140,680,64,2): raise ValueError('RF shape')
        y=np.stack([raw_features(raw[t],nz) for t in range(n)])
        a=im[:]
        target=reduce_axis(rf_z(np.hypot(a[...,0],a[...,1])),H_RF)
    if not (np.isfinite(y).all() and np.isfinite(target).all()):raise ValueError('non-finite')
    np.save(dst/(code+'_target.npy'),target)
    np.save(dst/(code+'_obs.npy'),y)
    return [dict(key=code,source=path.name,group=code[0],frames=n,width=w,height=H_RF,coils=64,
                 lines=RF_K,center=-1,anchors=0,raw_rx=64,depth=nz,averages=1,
                 target_saturation=float(np.mean(target>=.9999)))]

def ifft(a,axis):
    y=np.fft.ifft(np.fft.ifftshift(a,axes=axis),axis=axis,norm='ortho')
    return np.fft.fftshift(y,axes=axis).astype('complex64',copy=False)

def rss(z):
    return np.sqrt(np.sum(np.abs(ifft(z,-1))**2,axis=-3))

def readout(lines,kx,nx,center,nodes=H_MR):
    n=lines.shape[-1]
    if n>kx: raise ValueError('samples exceed encoded width')
    offset=kx-n if center*2<kx else 0
    if n!=kx:
        lines=np.pad(lines,[(0,0)]*(lines.ndim-1)+[(offset,kx-n-offset)])
    a=ifft(lines,-1)
    crop=min(kx,nx)
    x0=(kx-crop)//2
    return reduce_axis(a[...,x0:x0+crop,None],nodes)[...,0]
def acs(center):return slice(center-ACS//2,center+ACS//2)

def normalize_mr(z,center):
    # Only acquired calibration data from phase zero can set the normalization.
    first=np.zeros_like(z[0]); first[...,acs(center)]=z[0,...,acs(center)]
    scale=float(1.50*np.percentile(rss(first),99.5))
    if scale<=1e-12 or not np.isfinite(scale):raise ValueError('ACS normalization')
    nz=z/scale
    tgt=np.stack([rss(x) for x in nz],0)
    if not np.isfinite(tgt).all():raise ValueError('nonfinite target')
    return nz,tgt.clip(0,1),float((tgt>1.).mean())

def unpack_mr(path,dst):
    with h5py.File(path,'r') as f:
        z=mri_meta(f)
        if z['kz']!=1 or z['sets']!=1 or z['rep']!=1 or z['ky0']!=0:raise ValueError('unsupported acquisition')
        ns=z['slices']; w=z['ky']; p=z['phases']; c=z['ncoil']; k=z['kx']; mid=z['kyc']
        if not 0<=mid-ACS//2<mid+ACS//2<=w or mid!=w//2:raise ValueError(('ky center',w,mid))
        data=f['dataset/data']
        count=np.zeros((ns,p,w),dtype='i')
        nskip=0
        vol=np.zeros((ns,p,c,H_MR,w),dtype=np.complex64)
        for i in range(0,len(data),64):
            batch=data[i:i+64]; group=[]; keys=[]
            for row in batch:
                head=row['head']; flags=int(head['flags']); ix=head['idx']
                if flags & ((1<<18)|(1<<19)|(1<<22)|(1<<23)):
                    nskip+=1; continue
                if int(head['active_channels'])!=c:raise ValueError('coil count changed')
                key=(int(ix['slice']),int(ix['phase']),int(ix['kspace_encode_step_1']))
                if key[0]>=ns or key[1]>=p or key[2]>=w:raise ValueError(('encoding index',key))
                n=int(head['number_of_samples'])
                a=np.asarray(row['data'],dtype=np.float32).reshape(c,n,2)
                group.append(a[...,0]+1j*a[...,1])
                keys.append(key)
                center=int(head['center_sample'])
            if group:
                raw=np.stack(group)
                if z['pilot']:raw[:,:,[0,1,2,-1]]=0
                processed=readout(raw,k,z['reconX'],center)
                for key,line in zip(keys,processed):
                    sl,t,j=key
                    vol[sl,t,:,:,j]+=line
                    count[key]+=1
    if count.min()!=z['avg'] or count.max()!=z['avg']:
        raise ValueError(('coverage',int(count.min()),int(count.max()),z['avg'],nskip,
                          int((count==0).sum()),ns,p,w))
    vol/=z['avg']
    info=[]
    for u in range(ns):
        key=path.stem+'_s%02d'%u
        m,tgt,sat=normalize_mr(vol[u],mid)
        # Preserve all acquired coil phases and original native ky coordinates.
        np.save(dst/(key+'_target.npy'),tgt)
        np.save(dst/(key+'_obs.npy'),m)
        info.append(dict(key=key,source=path.name,group=path.stem,frames=p,width=w,height=H_MR,
             coils=c,lines=(w+3)//4,center=mid,anchors=ACS,depth=z['reconX'],averages=z['avg'],
             skipped=nskip,target_saturation=sat))
    return info

def split_mr(files):
    # File-grouped split, stratified jointly by view and scanner. Multislice volumes
    # may never cross splits. No independent subject identifier assumed in OCMR.
    rng=np.random.default_rng(271219)
    by={}
    for r in files:
        by.setdefault((r['view'],r['scanner']),[]).append(r['name'])
    d={};i=0
    for cat,ls in sorted(by.items()):
        for f in rng.permutation(sorted(ls)):
            d[str(f)]={1:'val',4:'test'}.get(i%6,'train')
            i+=1
    return d

def pack_one(row,dest):
    p=Path(os.environ['M27_EXTERNAL'])/row['dir']/row['name']
    if p.stat().st_size!=int(row['bytes']):raise ValueError('size')
    if row['sha256']:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(2**22),b''):h.update(chunk)
        if h.hexdigest()!=row['sha256']:raise ValueError('unexpected RF hash')
    res=unpack_mr(p,dest) if p.suffix=='.h5' else unpack_rf(p,dest)
    for m in res:
        m['view']=row['view']; m['scanner']=row['scanner']
    write_json(dest/(p.stem+'_meta.json'),res)
    return res

def run(task,out):
    base=Path(os.environ['M27_ROOT']);start=time.time()
    if not (base/'inventory/ok.json').exists():raise ValueError('no inventory')
    ismr=task.startswith('mr')
    files=[r for r in public_files() if r['name'].endswith('.h5' if ismr else '.hdf5')]
    if len(files)!=(165 if ismr else 25):raise ValueError('missing sources')
    parts=split_mr(files) if ismr else None
    write_json(out/'allocation.json',parts or {'rotation':'abcdef'})
    items=[];bad=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(pack_one,r,out):r['name'] for r in files}
        for i,q in enumerate(as_completed(futures)):
            try:
                items.extend(q.result())
                if i%5==0:print('ready',i+1,'of',len(files),futures[q],len(items),flush=True)
            except Exception as err:
                if not bad:traceback.print_exc()
                bad.append([futures[q],str(err)])
                print('failed',bad[-1],flush=True)
    write_json(out/'failures.json',bad)
    if bad:raise ValueError((len(bad),'files failed'))
    items.sort(key=lambda r:r['key'])
    if ismr:
        for i in items:i['split']=parts[i['source']]
    write_json(out/'index.json',items)
    info=dict(task=task,seconds=time.time()-start,commit=os.environ['M27_REV'],
              groups=len(set(i['group'] for i in items)),series=len(items),
              frames=sum(i['frames'] for i in items),widths=sorted(set(i['width'] for i in items)),
              max_saturation=max(i['target_saturation'] for i in items),
              mean_saturation=float(np.mean([i['target_saturation'] for i in items])))
    if ismr:
        info['subsets']={s:dict(files=sum(x==s for x in parts.values()),series=sum(i['split']==s for i in items),
            frames=sum(i['frames'] for i in items if i['split']==s)) for s in ('train','val','test')}
    write_json(out/'ok.json',info); print(info)

if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]))
