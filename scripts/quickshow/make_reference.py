"""On a compute node, rebuild the 86 kB validation reference from existing outputs.
No model loading, no inference, no case names or raw observations in the export.
"""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from benchmark import digest,mask_hash,baseline,STUDY,METRICS,PAYLOAD,payload

REF='flow-student-belief-fusion-ref-1977700'
FAST='flow-student-belief-fusion-expand2-1978013'
H50='15901107cc9675905477277847e8eb2bbdb615a581707a0f3ca94941ed770029'
H16='31525765202fd318c6585a235a0f37ebb11499199491793c9e1ec2566b949c42'


def js(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def tag(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def scores(folder,expected,n):
    r=js(folder/'analysis_receipt.json') if (folder/'analysis_receipt.json').exists() else js(folder/'verified.json')
    path=folder/'cases.csv'
    if (digest(folder/'analysis.tar.gz')!=expected or r.get('sha256',r.get('archive'))!=expected
            or digest(path)!=r.get('members',r.get('files'))['cases.csv']):
        raise ValueError('changed case file or summary')
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['arm']=='score' and int(r.get('steps',50))==(16 if n==64 else 50)]
    if len(rows)!=n or set(int(r['case']) for r in rows)!=set(range(n)):
        raise ValueError('case coverage')
    return sorted(rows,key=lambda r:int(r['case']))


def pack(masks,ref,fast):
    bits=np.zeros((160,64,14),np.uint8)
    lens=np.zeros(160,np.uint8)
    hashes=[]
    for i,(m,r) in enumerate(zip(masks,ref,strict=True)):
        n=len(m)
        if n!=int(r['frames']) or not 2<=n<=64 or m.dtype!=bool:
            raise ValueError('real frame count or mask dtype')
        h=mask_hash(m)
        if i<64 and (n!=int(fast[i]['frames']) or h[:16]!=fast[i]['mask_hash']):
            raise ValueError('quick reference mismatch')
        hashes.append(h)
        bits[i,:n]=np.packbits(m,axis=1,bitorder='big')
        lens[i]=n
    convert=lambda rows:np.asarray([[float(r[k]) for k in METRICS] for r in rows],np.float64)
    arrays=dict(frames=lens,masks=bits,fast=convert(fast),target=convert(ref))
    if payload(*arrays.values())!=PAYLOAD:
        raise ValueError('Source mismatch. The validation clip set, masks or scores have changed.')
    return arrays,hashes


def reconstruct(root,out):
    root=Path(root)
    out=Path(out)
    shared=root/REF
    info=js(shared/'model_run.json')
    if tag(info)!=STUDY or len(info['names'])!=160:
        raise ValueError('expected original validation manifest')
    ref=scores(shared,H50,160)
    fast=scores(root/FAST,H16,64)
    def masks():
        for name in info['names']:
            n=Path(name)
            if name!=n.name:
                raise ValueError('unexpected manifest entry')
            p=shared/'actions_score'/n.with_suffix('.npz')
            r=js(p.with_suffix('.json'))
            cold=shared/'cold'/p.name
            key=tag([info,name,digest(cold)])
            if digest(p)!=r['sha256'] or tag([key,{},'score'])!=r['source']:
                raise ValueError('trajectory identity')
            with np.load(p,allow_pickle=False) as data:
                yield data['mask']
    arr,h=pack(masks(),ref,fast)
    if (out/'benchmark.json').exists():
        # Re-entry is allowed only for the identical data bundle.
        prev,l,m,f,t=baseline(out)
        if (prev['study']!=STUDY or prev['masks']!=h or prev['head']!=info['score'] or
            prev['fm']!=info['f0'] or prev['teacher']!=info['teacher']):
            raise ValueError('output contains a different study')
        return prev
    out.mkdir(parents=True,exist_ok=True)
    dest=out/'benchmark.npz'
    with dest.open('xb') as f:
        np.savez_compressed(f,**arr)
    meta=dict(arm='score',head=info['score'],fm=info['f0'],teacher=info['teacher'],study=STUDY,
              cohort=tag(info['names']),cohort64=tag(info['names'][:64]),cohort96=tag(info['names'][:96]),
              split='val only, 20261126:val: + name, ascending SHA256 ranks [204,364)',
              masks=h,sha256=digest(dest),payload=PAYLOAD,metrics=list(METRICS),gpu='NVIDIA L20',
              precision='FP32',readout='immediate',cold=500,particles=2,lines=14,cap=64,
              source50=1977700,source16=1978013,source_masks=1977700,reference=H50,fast_archive=H16)
    with (out/'benchmark.json').open('x',encoding='utf8') as f:
        json.dump(meta,f,indent=2)
    baseline(out)
    return meta


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,help='outputs directory containing both validated SEU runs')
    parser.add_argument('out',type=Path,help='separate private folder to hold validation-only outputs')
    opt=parser.parse_args()
    result=reconstruct(opt.root,opt.out)
    print('LOCKED_REFERENCE',result['sha256'],PAYLOAD,flush=True)
