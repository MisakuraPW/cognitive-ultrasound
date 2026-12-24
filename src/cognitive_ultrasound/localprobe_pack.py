"""Small numerical report archive. No clip exports."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from .localprobe_data import ci

def pack(d,a,f):
    out={}
    def meta(name,p):
        out[name]=np.array(p.read_text())
    meta('emp',d/'summary.json')
    meta('train',f/'fit_lock.json')
    for s in ['val','test']:
        meta(s+'action',a/(s+'.json'))
        meta(s+'fit',f/(s+'.json'))
        ref=np.load(d/(s+'main0.npz'))
        for k in ['F0','Fm','Fp','C','noise','p','scores','support']:
            out[s+k]=ref[k].astype('f') if k in ['p','scores','support'] else np.rint(ref[k]*10000).astype('int16')
        act=np.load(a/(s+'crps0.npz'))
        for label in (['median','worst'] if s=='test' else []):
            v=np.load(d/(s+label+'.npz'))
            tag=s+label
            out[tag+'id']=v['video']
            for key in ['frame','mm']:
                out[tag+key]=np.rint((v[key]+1)*127.5).clip(0,255).astype('uint8')
            for key in ['']:
                out[tag+key]=act[label+key].astype('f')
        pairs={}
        for cont in ['group','continuous']:
            for m in [4,32]:
                def get(kind,n):
                    return np.load(f/f'{s}{cont}_{kind}_{m}_{n}.npz')
                direct=get('density',1)['per']
                for n in [1,2,4,8]:
                    old=get('old',n)['per']
                    for kind in ['noise','gaussian','jitter','density','mean']:
                        per=get(kind,1 if kind in ['mean','density'] else n)['per']
                        pairs[f'{cont}_{m}_{n}_{kind}-old']=[ci(per[k]-old[k]) for k in [0,4,5]]
                if m==32:
                    for kind in ['density','old','noise']:
                        model=get(kind,1 if kind=='density' else 4)
                        out[s+cont+kind]=np.rint(model['C']*10000).astype('int16')
                        out[s+cont+kind+'gain']=(ref['scores'][1]-model['per'][0]).astype('f')
        out[s+'pairs']=np.array(json.dumps(pairs))
    np.savez_compressed('report.npz',**out)
    p=Path('report.npz')
    print('PACK_OK',p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())

if __name__=='__main__':
    d=Path(sys.argv[2])
    pack(d,d.parent/'action-2077413',d.parent/'fit-2077409')
