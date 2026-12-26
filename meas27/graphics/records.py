"""Rebuild plotting tables from the verified downloads, without loading checkpoints."""
import csv,io,json,os,tarfile,hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np
ROOT=Path(os.environ.get("M27_REPORT",".")).resolve()
TAB=ROOT/'tables';FIG=ROOT/'figures';DATA=ROOT/'data'
FEEDS=['e7','e7wide','e8r','e8wide']
VERSIONS=['Base','T','D','P','TD','TP','DP','TDP']
PAIRS={'e7':'单条','e7wide':'整组','e8r':'单条','e8wide':'整组'}
def save_csv(name,rows):
    TAB.mkdir(parents=True,exist_ok=True)
    with (TAB/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def load_csv(name):
    with (TAB/name).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
@lru_cache(None)
def data(tar,key):
    with tarfile.open(DATA/(tar+'.tgz'),'r:gz') as t:
        v=t.extractfile(key).read()
    if key.endswith('.json'):return json.loads(v.decode('utf8'))
    if key.endswith('.csv'):return list(csv.DictReader(io.StringIO(v.decode('utf8'))))
    if key.endswith('.npz'):return np.load(io.BytesIO(v),allow_pickle=False)
    return v.decode().strip()
def summary(task):return data(task[:2],task+'/ok.json')
def score(task,metric='now',split='test'):return summary(task)['results'][split][metric]
def evi():return data('evidence','evidence/ok.json')
def binding(task,which='test'):return evi()[task+'_'+which]
def earlier():return json.loads((DATA/'coverage.json').read_text('utf8'))
def td(arm='TD'):return data('reference',arm+'/gain/test.json')
def save_tables():
    integrity=[dict(file=x.name,bytes=x.stat().st_size,sha256=hashlib.sha256(x.read_bytes()).hexdigest())
                    for x in sorted(DATA.iterdir()) if x.is_file()]
    save_csv('00_downloads.csv',integrity)
    ref=[]
    for k in VERSIONS:
        q=td(k); assert q['budget']==14 and q['cases']==500 and q['frames']==88167
        a=next(i for i in earlier()['jobs'] if i['version']==k)
        job=data('reference',k+'/allocations.tsv').splitlines()[-1].split()
        for mode in ['now','late']:
            z=q['metrics'][mode]
            ref.append(dict(key=k,job=job[0],revision=job[-1],device=q['device'],test=q['cases'],frames=q['frames'],lines=q['budget'],
                 variant=mode,epoch=q['checkpoint']['epoch'],validation=q['checkpoint']['selection'],
                 checkpoint=q['checkpoint']['sha256'],mean_width=a['coverage']['covered'],steps=a['steps'],
                 train_seconds=a['fit_wall_s'],val_seconds=a['val_wall_s'],**z))
    save_csv('01_TD_reference.csv',ref)
    angles=earlier()['warm_counts']
    for s in angles: assert sum(s['hits'])==87667*14
    save_csv('02_warm_hits.csv',[dict(column=j,**{s['version']:s['hits'][j] for s in angles}) for j in range(112)])
    rows={};bycell={};lines=[];delta=[]
    for task in FEEDS:
        cfg=summary(task)
        job=data(task[:2],task+'/revision').split()
        assert (job[0]==cfg['commit'] and cfg['inputs']['counts']['test']==[500,88167] and cfg['replicates']==9)
        kind=task[:2]
        bycell.setdefault(kind,[]).extend(dict(task=task,**d) for d in data(kind,task+'/cells.csv'))
        for s,metrics in cfg['results'].items():
            for key,d in metrics.items():
                head=dict(job=job[1],commit=cfg['commit'],task=task,split=s,target=key)
                rows.setdefault(kind,[]).append({**head,**d['means']})
                for comparator,e in d['paired'].items():
                    x,y=comparator.split('-')
                    assert np.isclose(e['delta'],d['means'][x]-d['means'][y])
                    delta.append(dict(**head,from_method=x,to_method=y,delta=e['delta'],lower=e['ci'][0],upper=e['ci'][1],
                             pct=e['relative_pct'],pct_lower=e['pct_ci'][0],pct_upper=e['pct_ci'][1],positive_fraction=e['improved']))
        design=data('centers',task+'/p37_d40.json')['geometry']
        for p in [26,37,46]:
            from ..events import plan
            d=plan(p,task.endswith('wide'))
            if p==37:assert d==design
            for k in ('history','S','A','B','target','other_hidden'):
                lines.append(dict(task=task,center=p,role=k,indices=' '.join(map(str,d[k]))))
    for i,kind in enumerate(['e7','e8']):
        save_csv(str(3+i).zfill(2)+'_'+kind+'_means.csv',rows[kind])
        save_csv(str(5+i).zfill(2)+'_'+kind+'_cells.csv',bycell[kind])
    save_csv('07_paired.csv',delta)
    save_csv('08_design.csv',lines)
    info=evi()
    for name in ['switches','calibration']:
        obs=[]
        for t in ['e7','e7wide']:
            for s in ['val','test']:
                q=binding(t,s)
                z=q[name]
                assert np.isclose(sum(y['mass'] for y in z),1.)
                if name=='switches':
                    a,b=z[1],z[2]
                    assert np.isclose(a['mass']+b['mass'],score(t,'now',s)['means']['switch'])
                    assert np.isclose(b['mass']*b['observed']-a['mass']*a['observed'],
                         score(t,'now',s)['paired']['past-latest']['delta'],rtol=1e-6)
                obs.extend(dict(task=t,split=s,**m) for m in z)
        save_csv('09_'+name+'.csv',obs)
    save_csv('10_added_cue.csv',[dict(task=t,split=s,feature=k,risk=m['means'][k],
                drop_pct=m['paired']['past-'+k]['relative_pct'],lo=m['paired']['past-'+k]['pct_ci'][0],
                hi=m['paired']['past-'+k]['pct_ci'][1])
              for t in ('e7','e7wide') for s in ('val','test') for m in [binding(t,s)['cues']]
              for k in ['amplitude','innovation','standard','latest']])
    for i in range(2):save_csv('11_validation_trace%d.csv'%i,data('evidence','evidence/sequence%d.csv'%i))
    for t in ['e8r','e8wide']:
        assert info[t]['max_drift']<1e-8 and info[t]['min_support']>=40
    print('Verified descriptive tables, paired deltas and signed switch decomposition')
if __name__=='__main__':save_tables()
