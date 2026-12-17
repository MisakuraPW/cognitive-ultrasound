"""Build or verify the train-only statistics for the cheap Q screen.

On a compute node with the original split, Python 3.10+, PyYAML and h5py:
    python fit_statistics.py "$POLAR" configs/splits/split.yaml --output /path/to/new/fit.npz

For local archives pass the .tar directly instead of the extracted directory.
The archive is only read. No patient, input path, or individual video is exported.
"""
from __future__ import annotations
import argparse,hashlib,io,json,os,re,tarfile
from pathlib import Path
for variable in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[variable]='1'
import numpy as np


SPLIT='ff7bf4498b03feea462bf556bfb751839ea13cc28a5d00f66d3ccc9f25fc7272'
SIZES={'q':(112,112),'history':(336,336),'mean':(112,112)}
CHECKS={'q':1.0735892454397806,'history':44.85555158122681,'mean':-78.89881330898238}


def manifest(path):
    import yaml
    folds=yaml.safe_load(Path(path).read_text(encoding='utf-8-sig'))
    ids=sorted(folds['train'],key=lambda x:hashlib.sha256(('20261126:train:'+x).encode()).digest())[896:1024]
    if (len(set(ids))!=128 or any(not re.fullmatch('0X[0-9A-F]{1,16}[.]hdf5',v) for v in ids)
        or set(ids)&(set(folds['val'])|set(folds['test']))
        or hashlib.sha256(json.dumps(ids,sort_keys=True).encode()).hexdigest()!=SPLIT):
        raise ValueError('unexpected split or overlap')
    return ids


def clip(file):
    import h5py
    with h5py.File(file,'r') as f:
        x=f['data/image'][:32].astype(np.float32)
    if x.shape!=(32,112,112) or not np.isfinite(x).all() or x.min()<-60.001 or x.max()>.001:
        raise ValueError('invalid polar sequence')
    x/=30
    x+=1
    return x


def videos(root,ids):
    root=Path(root)
    if root.is_dir():
        for name in ids:
            yield clip(root/'train'/name)
        return
    needed=set(ids)
    seen={}
    with tarfile.open(root,mode='r:') as f:
        for x in f:
            name=Path(x.name)
            if name.name not in needed:continue
            if (name.parent.name!='train' or not x.isfile() or name.name in seen or not 0<x.size<=256*1024**2):
                raise ValueError('duplicate or misclassified member')
            seen[name.name]=x
    if len(seen)!=len(ids):raise ValueError('incomplete training archive')
    with root.open('rb') as f:
        for name in ids:
            x=seen[name]
            f.seek(x.offset_data)
            yield clip(io.BytesIO(f.read(x.size)))


def moments(clip_iter):
    q=np.zeros((112,112));gram=np.zeros((336,336));sums=np.zeros((112,336))
    count=0
    for frame in clip_iter:
        x=np.asarray(frame,dtype=np.float64)
        if x.ndim!=3 or x.shape[1:]!=(112,112) or len(x)<3 or not np.isfinite(x).all() or np.max(abs(x))>1.0001:
            raise ValueError('unexpected image shape or range')
        count+=1
        dx=np.diff(x,axis=0).reshape(-1,112)
        q+=dx.T@dx/len(dx)
        t=len(x)-2
        for j in range(3):
            js=slice(112*j,112*(j+1))
            u=x[j:j+t]
            sums[:,js]+=u.mean(0)
            for k in range(j,3):
                ks=slice(112*k,112*(k+1))
                gram[js,ks]+=u.reshape(-1,112).T@x[k:k+t].reshape(-1,112)/(112*t)
    if count<1:raise ValueError('training inputs required')
    q/=count;gram/=count;sums/=count
    for j in range(3):
        for k in range(j+1,3):
            gram[k*112:(k+1)*112,j*112:(j+1)*112]=gram[j*112:(j+1)*112,k*112:(k+1)*112].T
    mean=sums.reshape(112,3,112).mean(1)
    center=np.tile(mean,(1,3))
    # Center each of the three slots at a shared angle-by-depth training mean.
    c=sums.T@center/112
    gram=gram-c-c.T+center.T@center/112
    return dict(q=q,history=gram,mean=mean)


def validate(fit):
    if set(fit)!=set(SIZES):raise ValueError('field mismatch')
    for key,shape in SIZES.items():
        v=fit[key]
        if (v.shape!=shape or not np.isfinite(v).all() or v.dtype.kind!='f' or
              abs(np.trace(v)-CHECKS[key])>1.e-8):raise ValueError('statistic changed')
        if key!='mean' and (not np.allclose(v,v.T,rtol=0,atol=1e-9) or np.linalg.eigvalsh(v)[0]<-1.e-8):
            raise ValueError('invalid empirical moment')


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('data',type=Path)
    a.add_argument('split',type=Path)
    dest=a.add_mutually_exclusive_group(required=True)
    dest.add_argument('--output',type=Path)
    dest.add_argument('--verify',type=Path)
    cfg=a.parse_args()
    f=moments(videos(cfg.data,manifest(cfg.split)))
    validate(f)
    if cfg.output:
        with cfg.output.open('xb') as handle:np.savez_compressed(handle,**f)
        print('FIT_WRITTEN',128,SPLIT)
    else:
        with np.load(cfg.verify,allow_pickle=False) as old:
            validate(old)
            err=max(float(np.max(abs(f[k]-old[k]))) for k in SIZES)
        if err>1e-10:raise ValueError('fit differs from frozen statistics')
        print('FIT_VERIFIED',128,SPLIT,'max_abs',err)


if __name__=='__main__':
    main()
