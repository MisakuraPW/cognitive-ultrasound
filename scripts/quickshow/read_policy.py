"""Read a complete 64-video 16-step or 64/96/160-video 50-step fusion_quick export.

This is a local postprocessor. It reads the original study receipts and uses
the packaged reference table directly. Never runs a model, never chooses
an action, and never imports non-anonymous records from the school.
"""
from __future__ import annotations
import argparse,csv,json,re
from pathlib import Path
import numpy as np
import benchmark as bench
from audit_replay import check, grid, write_new
from itertools import combinations

SEED=20261217
BASE_HEAD='a5b1014b1acc99bab83fab33fb1614713837d04dc773ab632b8d2187b86a42d3'
BASE_FM='e04e178b4f3d2dd8cbb92ae7fc01a80163c626a7474d3b4420db07315298cabd'
ORDER={64:'4089b667bd1dfc6f0152f6a7879176b57787f1bf8c485aca8896e6cd43515a9f',
       96:'133cf430aa97a52b459fb43f051756c64345f6b856aa67725c30cc0271ec9ebf',
       160:'7fcf05371ebfccd26dfc172424d0a03f0eb23e13c21aa19ba01f2e86fa212853'}


def reference(folder):
    meta,fr,m,fast,full=bench.baseline(folder)
    if not (meta['study']==bench.STUDY and meta['arm']=='score' and meta['fm']==BASE_FM
            and meta['head']==BASE_HEAD and meta['cohort']==ORDER[160]
            and meta['cohort64']==ORDER[64] and meta['cohort96']==ORDER[96]
            and bench.payload(fr,np.packbits(m,axis=2,bitorder='big'),fast,full)==bench.PAYLOAD):
        raise ValueError('unrecognized frozen study')
    return meta,fr,fast,full


def summary(model,runtime,rows,folder=bench.HERE):
    meta,lens,fast,full=reference(folder)
    n,arms,steps=model['count'],model['arms'],model['steps']
    if (type(n) is not int or n not in ORDER or model['order']!=ORDER[n] or 'indices' in model
        or model['cohort']!=bench.STUDY or model['warm_start']!=450 or
        not re.fullmatch('[0-9a-f]{40}',model['revision'])):
        raise ValueError('wrong study or subset. Use audit_replay for sampled audits.')
    identities=runtime['identities']
    if (len(set(arms))!=len(arms) or arms[:2]!=['f0','score'] or set(identities)!=set(arms)
        or identities['f0']!=BASE_FM or identities['score']!=BASE_HEAD or
        set(arms[2:])!=set(model['native'])|set(model['external']) or
        set(model['native'])&set(model['external']) or any(
           not re.fullmatch('[A-Za-z0-9_-]+',arm) or not re.fullmatch('[a-f0-9]{64}',v)
           for arm,v in identities.items()) or any(x['weights']!=identities[k] for k,x in model['native'].items())):
        raise ValueError('method identity')
    if (not steps or len(set(steps))!=len(steps) or not set(steps)<={16,50} or
            (16 in steps and n!=64) or len(rows)!=n*len(steps)*len(arms)):
        raise ValueError('unsupported study size, step count or incomplete grid')
    fresh={str(x['steps']) for x in rows if x['kind']=='fresh'}
    loads=runtime.get('loads',{})
    if (not fresh.issubset(loads.keys()) or not set(loads).issubset(map(str,steps))
        or any(info['device']!=meta['gpu'] for info in loads.values())):
        raise ValueError('device check failed')
    boot=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=10000)/n
    hashes={}
    blocks=[]
    for k in sorted(steps):
        batch=[x for x in rows if int(x['steps'])==k]
        ix=grid(batch,range(n),arms,k)
        for (i,a,_),r in ix.items():
            if (int(r['frames'])!=int(lens[i]) or not -1.000001<=float(r['ssim'])<=1.000001
                or min(float(r['mae']),float(r['unobserved_mae']))<0
                or r['kind'] not in {'existing'+str(k),'resumed','fresh'}
                or hashes.setdefault((i,a),r['mask_hash'])!=r['mask_hash']):
                raise ValueError('metric or trajectory mismatch')
            if a=='score' and r['mask_hash']!=meta['masks'][i][:16]:
                raise ValueError('different baseline mask')
        target=fast if k==16 else full[:n]
        x=np.array([[[float(ix[i,a,k][p]) for p in bench.METRICS]
            for a in arms] for i in range(n)],dtype=np.float64)
        drift=float(np.max(abs(x[:,1,:]-target)))
        if drift>1e-7: raise ValueError('baseline quality failed alignment')
        metrics=[]
        for u,v in combinations(range(len(arms)),2):
            # Report candidate minus preceding reference.
            delta=x[:,v,:]-x[:,u,:]
            q=np.quantile(boot@delta,[.025,.975],axis=0)
            fields={}
            for i,tag in enumerate(bench.METRICS):
                sig=-1 if tag=='unobserved_mae' else 1
                fields[tag]=dict(mean=float(delta[:,i].mean()),lo=float(q[0,i]),hi=float(q[1,i]),
                     wins=int(np.sum(sig*delta[:,i]>0)),ties=int(np.sum(delta[:,i]==0)))
            metrics.append(dict(arm=arms[v],reference=arms[u],delta=fields))
        state={}
        for a in arms:
            use=[ix[i,a,k] for i in range(n)]
            timing=np.array([[float(r[v]) for v in ('sync_s','steady_ms','first_warm_s')] for r in use])
            total=int(lens[:n].sum())-2*n
            if (np.any(timing<=0) or not np.isfinite(timing).all() or
                np.max(abs(timing[:,0]-timing[:,2]-timing[:,1]*(lens[:n].astype(int)-2)*.001))>1e-5):
                raise ValueError('time accounting')
            take=np.array([r['kind']=='fresh' for r in use])
            state[a]=dict(zip(bench.METRICS,map(float,x[:,arms.index(a),:].mean(0))))
            state[a].update(steady_ms=float((timing[:,0]-timing[:,2]).sum()*1000/total),
                   fresh=int(take.sum()),fresh_sync_s=float(timing[take,0].sum()))
        blocks.append(dict(steps=k,records=state,pairs=metrics,score_drift=drift))
    return dict(videos=n,warm_frames=int(lens[:n].sum())-n,revision=model['revision'],
        study=model['cohort'],order=ORDER[n],identities=identities,
        verified_devices=sorted(set(v['device'] for v in loads.values())),
        blocks=blocks,note='16-step results are a screen. Compare acquisition only within a step count. '
        'Counts of fresh executions exclude cache hits. A resumed control may lack new device metadata. '
        'Masks and shared RNG are checked by the producer, exported mask digests use 16 hex characters. '
        'Intervals resample videos. Unobserved MAE is on each method’s own support.')


def read(folder,archive):
    model,runtime,rows,receipt=check(archive)
    values=summary(model,runtime,rows,folder)
    values.update(archive=receipt)
    return values



EXAMPLE={
    "cases.csv": "a24e5561e648b18d756c7551c5c1862dd59b10e320b377860132b8d209cf940c",
    "model_run.json": "43c736643a69b69187550dee1d0d03a15504649459afedcbe7b66f7a8c682c43",
    "runtime.json": "ba7f3dbec59b069326c23a56e878075e367780e5cb8062925f42359d6dbb8261",
    "revision.txt": "56502708ff48c62d66c0ab8fa3bb486076ed5b0c16d132adb2049ecb95b9275f"
}


def example(folder=bench.HERE):
    """Read anonymized original member files, with their digests pinned before packaging."""
    src=Path(folder)/'示例_1978136'
    for name,checksum in EXAMPLE.items():
        if bench.digest(src/name)!=checksum:raise ValueError('changed demonstration')
    model,runtime=(json.loads((src/name).read_text(encoding='utf-8-sig'))
                   for name in ('model_run.json','runtime.json'))
    if model['revision']!=(src/'revision.txt').read_text(encoding='utf8').strip():
        raise ValueError('example revision')
    with (src/'cases.csv').open(encoding='utf-8-sig',newline='') as f:
        return model,runtime,list(csv.DictReader(f))


def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('export',type=Path,nargs='?')
    cmd.add_argument('--example',action='store_true')
    cmd.add_argument('--folder',type=Path,default=bench.HERE)
    cmd.add_argument('--output',type=Path)
    args=cmd.parse_args()
    if args.example==(args.export is not None):cmd.error('give one export directory OR --example')
    if args.example:
        result=summary(*example(args.folder),folder=args.folder)
        result['example_job']=1978136
        result['example_digests']=EXAMPLE
    else:
        result=read(args.folder,args.export)
    if args.output: write_new(args.output,result)
    print('n',result['videos'],'warm',result['warm_frames'])
    print('delta vs score for candidates, score vs f0 for the locked study')
    print('steps  method           dB [95% interval]               dSSIM   dMAE       wins')
    for group in result['blocks']:
        for row in group['pairs']:
            if row['reference']!='score' and row['arm']!='score': continue
            if row['arm']=='score' and row['reference']!='f0':continue
            d=row['delta'];y=d['psnr']
            print(f"{group['steps']:>5d}  {row['arm']:<16} {y['mean']:+.5f} [{y['lo']:+.5f}, {y['hi']:+.5f}]"
                  f"  {d['ssim']['mean']:+.5f} {d['unobserved_mae']['mean']:+.6f}  {y['wins']:>4d}")


if __name__=='__main__':
    main()
