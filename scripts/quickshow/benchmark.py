"""Validate an acquisition-only quick benchmark, or a fixed-mask backend screen.

Usage:
  python benchmark.py inspect
  python benchmark.py compare OTHER.csv --arm METHOD --protocol policy16
  python benchmark.py compare OTHER.csv --arm METHOD --protocol replay96

The CSV must use the original zero-based validation indices, never test.
One row per case for the requested method. See README_快评.md for all fields.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).absolute().parent
# Stable across NumPy ZIP and compression versions. Values are the locked 1977700/1978013 run.
PAYLOAD='75d9dd4343ea87912ba9f9a5da6aebd91a2a5f936ddd7441dfe97ef70bec08a5'
STUDY='7a460f8d899c754d775ad37a2928bc0ee1962b4c3d4e446dd2aa69a3bea480cc'


def payload(frames,bits,fast,target):
    packs=[np.asarray(v,dtype=k).tobytes() for v,k in zip([frames,bits,fast,target],['u1','u1','<f8','<f8'])]
    return hashlib.sha256(b''.join(packs)).hexdigest()

METRICS=('psnr','ssim','unobserved_mae')
PROTOCOLS={
    'policy16': (64,16,True),
    'policy50': (160,50,True),
    'replay64': (64,50,False),
    'replay96': (96,50,False),
    'replay160':(160,50,False),
}


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mask_hash(mask):
    mask=np.asarray(mask)
    if mask.ndim!=2 or mask.shape[1]!=112 or not np.isin(mask,[0,1]).all() or not (mask.sum(1)==14).all():
        raise ValueError('invalid real-frame acquisition mask')
    return hashlib.sha256(np.packbits(mask,axis=1,bitorder='big').tobytes()).hexdigest()


def baseline(folder=HERE):
    folder=Path(folder)
    meta=json.loads((folder/'benchmark.json').read_text(encoding='utf-8-sig'))
    store=folder/'benchmark.npz'
    if digest(store)!=meta['sha256']:
        raise ValueError('benchmark file changed')
    with np.load(store,allow_pickle=False) as src:
        lengths=src['frames'].copy()
        bits=src['masks'].copy()
        fast=src['fast'].copy()
        target=src['target'].copy()
    if (len(meta['masks'])!=160 or lengths.dtype.kind not in 'iu' or lengths.shape!=(160,) or int(lengths.sum())!=10223 or list(meta['metrics'])!=list(METRICS)
        or bits.dtype!=np.uint8 or bits.shape!=(160,64,14) or fast.shape!=(64,3) or target.shape!=(160,3)
        or not (np.isfinite(target).all() and np.isfinite(fast).all())
        or (lengths<2).any() or (lengths>64).any()):
        raise ValueError('incomplete initial arrays')
    if meta.get('study')==STUDY and (payload(lengths,bits,fast,target)!=PAYLOAD or
        (meta['precision'],meta['gpu'],meta['cold'],meta['readout'],meta['lines'],meta['particles'],
         meta['arm'])!=('FP32','NVIDIA L20',500,'immediate',14,2,'score')):
        raise ValueError('changed locked study payload or protocol')
    masks=np.unpackbits(bits,axis=2,bitorder='big').astype(bool)
    for i,(m,n) in enumerate(zip(masks,lengths)):
        if m[n:].any() or mask_hash(m[:n])!=meta['masks'][i]:
            raise ValueError('real frame digest mismatch')
    return meta,lengths,masks,fast,target


def compare(rows,arm,protocol,folder=HERE):
    meta,lens,masks,fast,target=baseline(folder)
    n,steps,policy=PROTOCOLS[protocol]
    data=[r for r in rows if r['arm']==arm]
    d={int(r['case']):r for r in data}
    if len(d)!=len(data) or set(d)!=set(range(n)):
        raise ValueError('expected each planned video exactly once, in the original cohort')
    for i,r in d.items():
        if (int(r['frames'])!=int(lens[i]) or int(r['steps'])<1
            or any(r[k]!=meta[k] for k in ('study','readout','precision'))
            or int(r['particles'])!=2 or int(r['lines'])!=14 or int(r['cold'])!=500
            or int(r['warm_count'])!=int(lens[i])-1 or r['gpu']!=meta['gpu']):
            raise ValueError('backend/case/timing contract mismatch')
        if policy and (int(r['steps'])!=steps or r['backend']!='casl'):
            raise ValueError('policy experiments require identical reconstruction')
        if r['cold_mask_sha']!=mask_hash(masks[i,:1]):
            raise ValueError('different initial mask')
        if not policy and r['mask_sha']!=meta['masks'][i]:
            raise ValueError('different actions in a fixed-action comparison')
        if not policy and r['backend']!=data[0]['backend']:
            raise ValueError('do not mix candidate backends')
        for key in ('mask_sha','revision','config_sha','weights_sha'):
            if len(r[key])!=(40 if key=='revision' else 64) or set(r[key])-set('0123456789abcdef'):
                raise ValueError('missing experiment identity')
    if len({(a['revision'],a['config_sha'],a['weights_sha'],a['steps']) for a in data})!=1:
        raise ValueError('method changed mid-batch')
    matrix=np.array([[float(d[i][k]) for k in METRICS] for i in range(n)])
    if (not np.isfinite(matrix).all() or (matrix[:,2]<0).any() or (np.abs(matrix[:,1])>1.00001).any()
           or any(not str(r['backend']).strip() for r in data)):
        raise ValueError('missing score')
    y=(fast if steps==16 else target)[:n]
    delta=matrix-y
    boot=np.random.default_rng(20261217).multinomial(n,np.full(n,1/n),size=10000)@delta/n
    scores={}
    for j,k in enumerate(METRICS):
        lo,hi=np.quantile(boot[:,j],[.025,.975])
        wins=(delta[:,j]*(1 if k!='unobserved_mae' else -1)>0).sum()
        scores[k]=dict(proposal=float(matrix[:,j].mean()),reference=float(y[:,j].mean()),
                       delta=float(delta[:,j].mean()),lo=float(lo),hi=float(hi),wins=int(wins))
    return dict(videos=n,warm_frames=int((lens[:n]-1).sum()),arm=arm,ref=meta['arm'],
                candidate_backend=data[0]['backend'],candidate_steps=int(data[0]['steps']),
                reference_steps=steps,metrics=scores,
                note='Candidate minus archived reference. Unobserved MAE uses each mask separately. '
                     'Check source receipts, hidden state, input values, keys, wall timing and metric code too.')


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--folder',type=Path,default=HERE)
    sub=arg.add_subparsers(dest='command',required=True)
    sub.add_parser('inspect')
    c=sub.add_parser('compare')
    c.add_argument('source',type=Path)
    c.add_argument('--arm',required=True)
    c.add_argument('--protocol',choices=PROTOCOLS,required=True)
    a=arg.parse_args()
    if a.command=='inspect':
        m,s,_,quick,full=baseline(a.folder)
        q={k:v for k,v in m.items() if k!='masks'}
        q['profiles']={label:dict(n=n,steps=steps,allow_new_mask=policy,
            warm=int((s[:n]-1).sum()),scores=dict(zip(METRICS,map(float,(quick if steps==16 else full)[:n].mean(0)))))
            for label,(n,steps,policy) in PROTOCOLS.items()}
    else:
        with a.source.open(encoding='utf-8-sig',newline='') as f:
            q=compare(list(csv.DictReader(f)),a.arm,a.protocol,a.folder)
    print(json.dumps(q,ensure_ascii=False,allow_nan=False,indent=2))


if __name__=='__main__':
    main()
