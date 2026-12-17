"""Score research project trajectories offline on the locked 160 validation videos.

    python quick_project.py --manifest SHARED/model_run.json --data POLAR \
       --arm f0=SHARED/actions_f0 --arm candidate=TRIAL/actions_candidate \
       --n 64 --out NEW_OUTPUT

Requires NumPy and h5py. Images are never copied to output. Works on a
compute node or on a workstation, without CUDA, JAX or training packages.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse,json,time,csv,hashlib,re
from pathlib import Path
import numpy as np
from fast_panel import dual,stats,read_fit

ORDER='7fcf05371ebfccd26dfc172424d0a03f0eb23e13c21aa19ba01f2e86fa212853'


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def truth(path,expected):
    import h5py
    with path.open('rb') as stream:
        head=stream.read(65536)
        stream.seek(max(path.stat().st_size-65536,0))
        tail=stream.read(65536)
    if (path.stat().st_size!=expected['bytes'] or
        hashlib.sha256(head+tail).hexdigest()!=expected['head_tail_sha256']):
        raise ValueError('Mismatch of polar data size or header/trailer')
    with h5py.File(path,'r') as f:
        t=f['data/image'][:64].astype(np.float32)
    if t.shape[1:]!=(112,112) or not 2<=len(t)<=64 or not np.isfinite(t).all() or t.min()<-60.001 or t.max()>.001:
        raise ValueError('bad polar input')
    return t/30+1


def actions(path,length):
    rec=read(path.with_suffix('.json'))
    if rec['sha256']!=sha(path) or not rec.get('source'):
        raise ValueError('artifact provenance')
    with np.load(path,allow_pickle=False) as src:
        if 'mask' in src:
            m=src['mask']
        elif 'bits' in src and src['bits'].shape==(length,14):
            m=np.unpackbits(src['bits'],axis=1)
        else:
            raise ValueError('expected mask or packed bits')
    if m.shape!=(length,112) or not np.isin(m,[0,1]).all() or not (m.sum(1)==14).all():
        raise ValueError('acquisition mask shape, range or budget')
    return m.astype(bool),rec['sha256'],rec['source']


def run(manifest,data,arms,n,baseline,fit_file,out):
    start=time.perf_counter()
    if not 2<=n<=160 or baseline not in arms or len(arms)<2:
        raise ValueError('need baseline and at least one candidate and 2..160 clips')
    if any(not re.fullmatch('[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,63}',a) for a in arms):
        raise ValueError('arm names should be simple identifiers')
    info=read(manifest)
    if (digest(info['names'])!=ORDER or info['order']!=ORDER or len(info['names'])!=160 or
        info['lines']!=14 or info['cap']!=64 or info['backend']!=[500,50] or
        info['precision']!='fp32'):
        raise ValueError('require the locked validation manifest')
    if out.exists():
        raise FileExistsError('do not overwrite an existing output')
    fit=read_fit(fit_file)
    rows=[]
    for i,name in enumerate(info['names'][:n]):
        x=truth(data/'val'/name,info['files'][name])
        part=[]
        first=None
        for tag,root in arms.items():
            path=root/Path(name).with_suffix('.npz')
            mask,key,origin=actions(path,len(x))
            if first is None:
                first=mask[0]
            if not np.array_equal(first,mask[0]):
                raise ValueError('unpaired cold mask')
            # The shared reference has its own archived cold observation.
            if tag=='f0':
                fp=manifest.parent/'cold'/path.name
                if sha(fp)!=read(fp.with_suffix('.json'))['sha256']:
                    raise ValueError('cold receipt')
                with np.load(fp,allow_pickle=False) as a:
                    if not np.array_equal(a['mask'],mask[0]):
                        raise ValueError('cold mask does not match F0')
                    if not np.array_equal(a['measurement'][...,0],np.where(mask[0][None,:],x[0],0)):
                        raise ValueError('cold measurements changed')
            score,_=dual(x,mask,fit)
            part.append(dict(case=i,arm=tag,artifact=key,source=origin,**score))
        ref=next(r for r in part if r['arm']==baseline)
        for r in part:
            for u in ('Q','h4','window'):
                k='Q' if u=='Q' else 'q_'+u
                r['delta_'+u]=r[k]-ref[k]
        rows.extend(part)
    summary=stats(rows,baseline)
    summary.update(manifest_sha=sha(manifest),order=digest(info['names'][:n]),fit_sha=sha(fit_file),
                   wall_io_score_s=time.perf_counter()-start,
                   caution='Checks receipts and physical input, cannot prove an external policy was causal.')
    out.mkdir(parents=True,exist_ok=False)
    def write(name,values):
        with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
            table=csv.DictWriter(f,fieldnames=list(values[0]))
            table.writeheader()
            table.writerows(values)
    write('panel.csv',rows)
    for a in arms:
        if a!=baseline:
            write('contrast_'+a+'.csv',[dict(case=r['case'],delta_Q=r['delta_Q']) for r in rows if r['arm']==a])
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--arm',action='append',required=True,help='label=path/to/actions_label')
    p.add_argument('--base',default='f0')
    p.add_argument('--n',default=64,type=int)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fit',type=Path,default=Path(__file__).with_name('fit.npz'))
    args=p.parse_args()
    a={q.split('=',1)[0]:Path(q.split('=',1)[1]) for q in args.arm}
    if len(a)!=len(args.arm):
        p.error('duplicate arm name')
    print(json.dumps(run(args.manifest,args.data,a,args.n,args.base,args.fit,args.out),indent=2,allow_nan=False))
if __name__=='__main__':
    main()
