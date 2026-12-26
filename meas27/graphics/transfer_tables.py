"""Statistics for the two measurement adapters. Independent groups, no clip pooling."""
from collections import defaultdict
from functools import lru_cache
import hashlib,tarfile
from dataclasses import dataclass
import numpy as np
from .records import DATA, data, save_csv

DOMAINS=('rf','mr')
LABELS={'rf':'Technion','mr':'OCMR'}
MODES=('raw','now','lag')
METRICS=('psnr','ssim','mae','nrmse')
ARM=('active','random')
PAIRINGS=(('active_now','active_raw'),('active_lag','active_now'),
          ('active_now','random_now'),('active_lag','random_lag'),
          ('active_raw','random_raw'),('random_lag','random_now'))

def by_group(rows,attribute):
    by=defaultdict(list)
    for row in rows:
        by[row[attribute]].append(row)
    return dict(sorted(by.items()))

def av(records,key):
    v=np.asarray([float(r[key]) for r in records])
    if not len(v) or not np.isfinite(v).all():raise ValueError(('invalid metric',key))
    return float(v.mean())

def group_stats(rows,keys):
    """Average clips inside their original fold subject or file, then give groups equal weight."""
    by=by_group(rows,'group')
    grouped=[dict(group=g,series=len(rs),frames=sum(int(x['frames']) for x in rs),
                  **{k:av(rs,k) for k in keys}) for g,rs in by.items()]
    return grouped,{k:av(grouped,k) for k in keys}

def combine(rows):
    return dict(cold=av(rows,'cold_ms'),warm=av(rows,'warm_ms'),
                pick=av(rows,'select_mask_ms'),
                seconds=sum(float(v['wall_s']) for v in rows),
                wall_fps=sum(int(v['frames']) for v in rows)/sum(float(v['wall_s']) for v in rows))

def decision_stats(rows,mr):
    heads=[]
    anchors=10 if mr else 0
    for row in rows:
        h={k:row[k] for k in ('group','frames')}
        n,w=int(row['lines']),int(row['width'])
        for key,start in [('overlap',n),('coverage',w)]:
            x=float(row[key])
            free=(start*x-anchors)/(start-anchors)
            if not (-1.e-5<=free<=1.00001):raise ValueError('free fraction')
            h[key]=x
            h['free_'+key]=min(1,max(0,free))
        h['rate']=n/w
        heads.append(h)
    return group_stats(heads,('overlap','coverage','free_overlap','free_coverage','rate'))

def compare(v1,v0,high=True,size=5000):
    """Paired, group-averaged difference. Resampling is descriptive at the available unit."""
    delta=np.asarray(v1,dtype=float)-np.asarray(v0,dtype=float)
    if not np.isfinite(delta).all() or not len(delta):raise ValueError('invalid pairs')
    draw=np.random.default_rng(4021).integers(len(delta),size=(size,len(delta)))
    lo,hi=np.quantile(delta[draw].mean(1),[.025,.975])
    return dict(delta=float(np.mean(delta)),median=float(np.median(delta)),
                better=int(((delta if high else -delta)>0).sum()),ties=int((delta==0).sum()),
                n=len(delta),lo=float(lo),hi=float(hi),minimum=float(delta.min()),maximum=float(delta.max()))

@dataclass
class Sheet:
    dom:str
    job:str
    partition:str
    check:str
    label:str
    index:list
    meta:dict
    full:dict
    rows:list
    curves:list
    example:object
    units:dict
    scores:dict
    parts:dict
    diff:dict
    qtime:dict

@lru_cache(None)
def sheet(dom):
    assert dom in DOMAINS
    audit=dom+'audit'
    pack=dom+'pack/'
    meta=data('pack27',pack+'ok.json')
    index=data('pack27',pack+'index.json')
    full=data(audit,audit+'/ok.json')
    audited=data(audit,audit+'/revision').split()
    rows=data(audit,audit+'/cases.csv')
    curves=data(audit,audit+'/curve.csv')
    ex=data(dom+'view',audit+'/display.npz')
    receipt=data(audit,full['source']+'/revision').split()
    job=receipt[1]
    assert full['revision']==audited[0]
    with tarfile.open(DATA/'pack27.tgz','r:gz') as z:
        assert hashlib.sha256(z.extractfile(pack+'index.json').read()).hexdigest()==full['index']
    series=full['verified']
    group_count=full['group_count']
    nf=full['frames']
    mr=dom=='mr'
    assert len(rows)==2*series
    assert (series,group_count,nf)==((47,27,1021) if mr else (25,6,777))
    ix={x['key']:x for x in index}
    c=by_group(curves,'fold')
    assert set(c)==set(full['folds'])
    for key,fold in full['folds'].items():
        assert receipt[0]==fold['revision']
        assert len(c[key])==fold['epoch']
        assert int(c[key][-1]['steps'])==fold['steps']
        assert abs(sum(float(r['train_s']) for r in c[key])-fold['train_s'])<.01
        assert abs(sum(float(r['val_s']) for r in c[key])-fold['val_s'])<.01
        best=max((a for a in c[key] if a['measurement']=='gain'),key=lambda u:float(u['validation']))
        assert int(best['epoch'])==fold['locked']['epoch']
        assert abs(float(best['validation'])-fold['locked']['validation'])<1e-6
        for split,keys in fold['split'].items():
            assert sum(ix[k]['frames'] for k in keys)==fold['frames'][split]
            assert len(keys)==fold['counts'][split]
    assert all((r['group']==ix[r['key']]['group'] and r['key'] in
                full['folds'][r['fold']]['split']['test']) for r in rows)
    assert ex['images'].shape==(4,ix[str(ex['key'])]['height'],ix[str(ex['key'])]['width'])
    assert np.array_equal(ex['mask'][0],ex['random'][0])
    eligible={k for k,r in ix.items() if r.get('split','test')=='test'}
    units={};scores={};parts={};timing={}
    for arm,rs in by_group(rows,'arm').items():
        assert arm in ARM and len(rs)==len(eligible) and {x['key'] for x in rs}==eligible
        assert sum(int(z['frames']) for z in rs)==nf
        parts[arm]=decision_stats(rs,mr)
        for mode in MODES:
            fields=list(METRICS) if mr else list(METRICS)+['unmeasured_mae']
            arr=[dict(group=r['group'],frames=r['frames'],**{f:r[mode+'_'+f] for f in fields}) for r in rs]
            k=arm+'_'+mode
            units[k],scores[k]=group_stats(arr,fields)
            assert len(units[k])==group_count
            if arm=='active' and mode!='raw':
                timed=[dict(group=r['group'],frames=r['frames'],**{v:r[mode+'_'+v]
                   for v in ('cold_ms','warm_ms','select_mask_ms','wall_s')}) for r in rs]
                timing[mode]=combine(timed)
    diff={}
    for now,ref in PAIRINGS:
        assert [x['group'] for x in units[now]]==[x['group'] for x in units[ref]]
        for key in scores[now]:
            d=compare([x[key] for x in units[now]],[x[key] for x in units[ref]],key in ('psnr','ssim'))
            assert abs(d['delta']-(scores[now][key]-scores[ref][key]))<1e-8
            diff[(now,ref,key)]=d
    return Sheet(dom,job,receipt[2],audited[1],LABELS[dom],index,meta,full,rows,curves,ex,units,scores,parts,diff,timing)

def dataset_splits():
    lines=[]
    for dom in DOMAINS:
        for r in data('pack27',dom+'pack/index.json'):
            lines.append(dict(domain=dom,series=r['key'],source=r['source'],group=r['group'],
                split=r.get('split','rotate'),frames=r['frames'],height=r['height'],width=r['width'],
                lines=r['lines'],anchors=r['anchors'],coils_rx=r['coils'],averages=r['averages'],
                scanner=r['scanner'],view=r['view'],reference_saturation=r['target_saturation']))
    save_csv('12_input_series.csv',lines)

def write_reports():
    dataset_splits()
    stats=[];units=[];delta=[];time=[];runs=[];curves=[];cover=[];cases=[]
    for dom in DOMAINS:
        s=sheet(dom)
        for k in s.scores:
            ctx=dict(domain=dom,version=k)
            stats.append(dict(**ctx,groups=s.full['group_count'],series=s.full['verified'],frames=s.full['frames'],**s.scores[k]))
            for r in s.units[k]:units.append({**ctx,**r})
        for (a,b,key),r in s.diff.items():
            delta.append(dict(domain=dom,first=a,second=b,metric=key,**r))
        for mode,perf in s.qtime.items():
            time.append(dict(domain=dom,mode=mode,**perf))
        for f,r in s.full['folds'].items():
            runs.append(dict(domain=dom,train_job=s.job,partition=s.partition,audit_job=s.check,fold=f,train_rev=r['revision'],
                audit_rev=s.full['revision'],seed=r['seed'],gpu=r['gpu'],torch=r['torch'],amp=r['amp'],
                inference=r['inference'],parameters=r['parameters'],epochs=r['epoch'],steps=r['steps'],
                best_epoch=r['locked']['epoch'],validation=r['locked']['validation'],checkpoint=r['locked']['sha'],
                train_s=r['train_s'],val_s=r['val_s'],test_s=r['test_s'],peak_gib=r['peak_gib'],
                **{'series_'+k:v for k,v in r['counts'].items()},**{'frames_'+k:v for k,v in r['frames'].items()}))
        for a,(rx,mean) in s.parts.items():
            cover.extend(dict(domain=dom,arm=a,**r) for r in rx)
        curves.extend(dict(domain=dom,**r) for r in s.curves)
        cases.extend(dict(domain=dom,**r) for r in s.rows)
    for name,rows in zip(('13_scores','14_groups','15_paired','16_speed','17_train','18_curves','19_masks','20_series'),
                         (stats,units,delta,time,runs,curves,cover,cases)):
        assert all(set(r)<=set(rows[0]) for r in rows)
        save_csv(name+'.csv',rows)
    print('Checked both grouped test protocols, epoch selection, acquisition counts, and timing')

if __name__=='__main__':write_reports()
