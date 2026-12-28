"""Cross-read frozen OCMR trajectories and compute paired source-file contrasts."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from .model import Model, MODES
from .run import test, table, PROTOCOLS, INDEX, sha, SEED
from .pack import dump

CONTRASTS=[('pilot','past'), ('geom','pilot'), ('pair','geom'), ('joint','pair'),
           ('joint','blind'), ('wide','joint'), ('joint','point'), ('joint','mixed')]
PROBES=['psnr','ssim','mae','nmse','temporal_mae']

def write(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def item(row):
    return (row['key'],row['protocol'],row['R'])

def paired(active,control,metric):
    if set(active)!=set(control) or not active:raise RuntimeError("unpaired files")
    keys=sorted(active)
    delta=np.array([active[k][metric]-control[k][metric] for k in keys])
    rng=np.random.default_rng(SEED)
    estimates=delta[rng.integers(0,len(keys),size=(10000,len(keys)))].mean(1)
    lo,hi=np.quantile(estimates,[.025,.975])
    return dict(delta=delta.mean(),low=lo,high=hi,n_positive=(delta>0).sum(),files=len(delta))

def aggregate(all_results,out):
    distinct=defaultdict(list)
    for (reader,arm),rows in all_results.items():
        for row in rows:
            for delay,measure in [('instant','timing'),('lag1','timing_lag')]:
                payload=dict(row[delay])
                for k in ('actual_R','lines','acs','outer_R','free_overlap'):
                    payload[k]=row[k]
                if reader=='own':
                    payload.update({k:v for k,v in row[measure].items()
                                    if k.endswith('_ms') or k in ('wall_s','fps')})
                for stratum in ('all','scanner='+str(row['scanner']),'view='+str(row['view'])):
                    key=reader,row['protocol'],row['R'],delay,stratum,arm,row['group']
                    distinct[key].append(payload)
    def mean(a):
        return {k:float(np.mean([r[k] for r in a])) for k in a[0]}
    grouped=defaultdict(lambda:defaultdict(dict))
    for (*context,arm,group),values in distinct.items():
        grouped[tuple(context)][arm][group]=mean(values)
    summary=[];diffs=[]
    for (reader,p,r,d,s),arms in sorted(grouped.items()):
        common=dict(reader=reader,protocol=p,R=r,output=d,stratum=s)
        for arm,values in arms.items():
            summary.append(dict(**common,model=arm,files=len(values),**mean(list(values.values()))))
        if s!='all':continue
        for a,b in CONTRASTS:
            for metric in PROBES:
                diffs.append(dict(**common,model=a,control=b,metric=metric,**paired(arms[a],arms[b],metric)))
    write(out/'source_macro.csv',summary)
    write(out/'paired.csv',diffs)
    return len(summary),len(diffs)

def ready(base,mode,expect):
    root=base/mode
    done=json.loads((root/'ok.json').read_text())
    lock=json.loads((root/'lock.json').read_text())
    if (done['index']!=INDEX or done['mode']!=mode or lock['sha']!=done['weights'] or
        lock['sha']!=sha(root/'best.pt') or lock['epoch']!=done['best_epoch']):
        raise RuntimeError('incompatible model '+mode)
    results=json.loads((root/'test.json').read_text())
    if len(results)!=len(expect) or {item(z) for z in results}!=expect:
        raise RuntimeError('trajectory coverage '+mode)
    return results,done

def main(out):
    base=out.parent
    rows=table(base)['test']
    expect={(r['key'],p,k) for r in rows for p,k in PROTOCOLS}
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    dev=torch.device('cuda')
    all_results={};weights={}
    for arm in MODES:
        active,done=ready(base,arm,expect)
        all_results['own',arm]=active
        weights[arm]=done['weights']
    net=Model('mixed').to(dev,memory_format=torch.channels_last)
    net.load_state_dict(torch.load(base/'mixed/best.pt',map_location=dev,weights_only=True))
    all_results['shared','mixed']=all_results['own','mixed']
    for arm in MODES:
        if arm=='mixed':continue
        print('locked mixed reconstruction of',arm,flush=True)
        force={item(row):row['mask'] for row in all_results['own',arm]}
        dest=out/arm
        dest.mkdir(exist_ok=True)
        replay=test(net,base/'pack',rows,dev,dest,force)
        if {item(z):z['mask'] for z in replay}!=force:raise RuntimeError('replay diverged')
        all_results['shared',arm]=replay
    ns,nd=aggregate(all_results,out)
    dump(out/'ok.json',dict(weights=weights,reader='mixed',index=INDEX,n_summary=ns,n_paired=nd,
                            paired_unit='source file',bootstrap=10000,gpu=torch.cuda.get_device_name()))

if __name__=='__main__':main(Path(sys.argv[1]))
