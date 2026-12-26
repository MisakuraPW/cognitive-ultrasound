"""Full training, locked validation and autonomous test per measurement-policy arm."""
import csv
import os
import sys
import numpy as np
from pathlib import Path
import torch
from cognitive_ultrasound.field_mechanism import write_rows,write_json
from meas27.training import partition,grouped
from meas27.transfer import mainfold
from .mrbench import locked,inventory,setup,read,cold
from .actions import Experiment

ARMS={'tech':('rich','set','richset','focus','focusset'),
      'tue':('plain','set','rich','richset'),
      'mri':('score','set')}

def tue_split(rows,i):
    ids=sorted({v['group'] for v in rows})
    if len(ids)!=12 or i not in range(6):raise ValueError((ids,i))
    groups=[ids[j:j+2] for j in range(0,12,2)]
    return {s:[r for r in rows if ('test' if r['group'] in groups[i] else
               'val' if r['group'] in groups[(i+1)%6] else 'train')==s]
            for s in ('train','val','test')}

def phase(src,training):
    # On the training subjects only, compare the two candidate demod conventions.
    # This chooses a single convention for all observations of the fold.
    stats=[]
    for r in training:
        x=np.load(src/(r['key']+'_obs.npy'),mmap_mode='r')
        y=np.load(src/(r['key']+'_target.npy'),mmap_mode='r')
        stats.append(dict(group=r['group'],**{str(i):float(np.abs(x[:,i]-y).mean()) for i in (1,2,3)}))
    losses=grouped(stats,['1','2','3'])
    return (2 if losses['2']<=losses['3'] else 3),losses

def prepare(domain,mode,src,rows,i):
    method=None
    record=dict(domain=domain,mode=mode,plan='conditional' if mode.endswith('set') else 'one shot',
                receiver='none' if domain=='mri' else 'meas27 memory',
                nfe_cold=4,nfe_warm=2,particles=4,seed=811)
    if domain=='mri':
        parts=inventory(src)
        method,sha=locked(src)
        record.update(sense=method,lock=sha,feedback='immediate only')
    elif domain=='tech':
        parts=partition(rows,i)
        record['fold']=i
        if mode.startswith('focus'):
            j,errors=phase(src,parts['train'])
            record['receiver_mae_train']=errors
            record['channels']=[0,j,1,j+2,6,j+5]
    elif domain=='tue':
        parts=tue_split(rows,i)
        record.update(channels=[0,2,1,4,6,7],target='single-transmit DAS envelope on complete 80-angle sector')
    else:raise ValueError(domain)
    if 'channels' in record:
        for role,rr in parts.items():
            parts[role]=[dict(r,channels=record['channels']) for r in rr]
    tokens=[{r['group'] for r in g} for g in parts.values()]
    assert all(tokens) and len(set.union(*tokens))==sum(map(len,tokens))
    record['primary']='RSS' if domain=='mri' else ('focused' if mode.startswith('focus') or
            (domain=='tue' and mode.startswith('rich')) else 'mean amplitude')
    return dict(data=parts,factory=lambda:Experiment(domain,mode,method),details=record)

def audit(dst,held,domain):
    expected={q['key']:q for q in held}
    codes={(v['key'],v['arm']):v['mask'] for v in read(dst/'selections.json')}
    if set(codes)!={(k,a) for k in expected for a in ('active','random')}:
        raise ValueError('missing action records')
    results=[]
    for arm in ('active','random'):
        with (dst/(arm+'.csv')).open() as f:rows=list(csv.DictReader(f))
        if len(rows)!=len(expected) or {r['key'] for r in rows}!=set(expected):
            raise ValueError('wrong evaluation set')
        for r in rows:
            key=r['key']; q=expected[key]
            n,w,k=q['frames'],q['width'],q['lines']
            bits=np.unpackbits(np.frombuffer(bytes.fromhex(codes[key,arm]),dtype='u1').reshape(n,-1),axis=1)
            if bits[:,w:].any() or not (bits.sum(1)==k).all():raise ValueError('budget')
            m=bits[:,:w].astype(bool)
            mr=domain=='mri'
            if not np.array_equal(m[0],cold(w,k,mr).numpy()):raise ValueError('initial exposure')
            if mr and not m[:,w//2-5:w//2+5].all():raise ValueError('ACS')
            idx=np.stack([np.flatnonzero(a) for a in m[1:]])
            gap=np.diff(np.c_[-np.ones(n-1),idx,np.full(n-1,w)],axis=1)-1
            extras=dict(max_gap=float(gap.max(1).mean()),adjacent=float((np.diff(idx,axis=1)==1).mean()),
                        both_edges=float(m[1:,[0,-1]].all(1).mean()),
                        coverage8=float(np.lib.stride_tricks.sliding_window_view(m[1:],8,axis=0).any(-1).mean()))
            fields={k:float(v) for k,v in r.items() if k not in ('key','group','source','arm')}
            if not all(np.isfinite(x) for x in fields.values()):raise ValueError('nonfinite')
            if not mr:
                for p in ('now','lag','raw'):
                    fields[p+'_measured_mae']=(fields[p+'_mae']-(1-k/w)*fields[p+'_unmeasured_mae'])*w/k
            results.append(dict(key=key,group=q['group'],arm=arm,**fields,**extras))
    return results

def run(task,out):
    domain,mode=task.split('-')[0],task.split('-')[-1]
    if mode not in ARMS[domain]:raise ValueError(task)
    dev=setup()
    old=Path(os.environ['M27_ROOT'])
    root=Path(os.environ['M28_ROOT'])
    src=(old/'mrpack' if domain=='mri' else old/'rfpack' if domain=='tech' and
         not mode.startswith('focus') else root/(domain+'pack'))
    rows=read(src/'index.json')
    done=read(src/'ok.json')
    if len(rows)!=done['series'] or sum(r['frames'] for r in rows)!=done['frames']:
        raise ValueError('input pack incomplete')
    folds={'mri':[None],'tech':list('abcdef'),'tue':list(range(6))}[domain]
    full=[]
    for i in folds:
        options=prepare(domain,mode,src,rows,i)
        tag='mr' if i is None else str(i) if domain=='tech' else 'split'+str(i)
        folder=out/tag
        torch.cuda.reset_peak_memory_stats()
        if not (folder/'result.json').is_file():
            mainfold(src,rows,None if domain=='mri' else tag,folder,dev,setup=options)
        full.extend(audit(folder,options['data']['test'],domain))
    keys=[q['key'] for q in rows if domain!='mri' or q['split']=='test']
    if sorted([r['key'] for r in full if r['arm']=='active'])!=sorted(keys):raise ValueError('coverage')
    stats={}
    for a in ('active','random'):
        part=[r for r in full if r['arm']==a]
        write_rows(out/(a+'.csv'),part)
        metrics=[k for k in part[0] if k not in ('key','group','arm')]
        results=grouped(part,metrics)
        if a=='active':
            for mode in (['now'] if domain=='mri' else ['now','lag']):
                results[mode+'_whole_fps']=sum(r['frames'] for r in part)/sum(r[mode+'_wall_s'] for r in part)
        stats[a]=results
    rec=dict(task=task,rev=os.environ['M27_REV'],groups=len({r['group'] for r in full}),
             frames=sum(int(r['frames']) for r in full if r['arm']=='active'),series=len(keys),
             gpu=torch.cuda.get_device_name(),results=stats)
    write_json(out/'ok.json',rec)
    print('AUDIT',rec)

if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]))
