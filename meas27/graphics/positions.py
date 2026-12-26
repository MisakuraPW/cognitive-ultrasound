"""Descriptive warm-line allocation, with cold frame and obligatory MRI lines removed."""
import numpy as np
from functools import lru_cache
from .records import data,save_csv
from .transfer_tables import sheet,DOMAINS,group_stats
from ..audit import verify_record

FIELDS=['end_pair_rate','end_pair_count','end_share','central_share','span8','gap','longest_repeat']

def counts(m,anchors):
    t,w=m.shape
    assert (t>=9 and w>anchors+2 and anchors%2==0)
    u=m[1:].astype(bool).copy()
    mid=w//2
    free=np.ones(w,dtype=bool)
    if anchors:
        free[mid-anchors//2:mid+anchors//2]=False
        assert np.all(u[:,~free])
    u[:,~free]=False
    center=abs(np.arange(w)+.5-w/2)<=w/8
    n=u.sum(axis=1)
    assert np.min(n)==np.max(n) and np.min(n)>0
    end=u[:,[0,w-1]].sum(axis=1)
    hits=np.lib.stride_tricks.sliding_window_view(u[:,free],8,axis=0).any(-1)
    run=np.zeros(w,dtype=int)
    longest=0
    for row in u:
        run=(run+1)*row
        longest=max(longest,run.max())
    # A gap refers to consecutive unmeasured native indices, ACS are always measured.
    return dict(end_pair_rate=float(np.mean(end==2)),end_pair_count=float(end.mean()),
                end_share=float(np.mean(end/n)),central_share=float(np.mean(u[:,center].sum(1)/n)),
                span8=float(hits.mean()),gap=float(np.mean([np.diff(np.r_[-1,np.flatnonzero(mask),w]).max()-1 for mask in m[1:]])),
                longest_repeat=int(longest))


@lru_cache(None)
def study(dom):
    s=sheet(dom)
    mr=dom=='mr'
    prefix='mrtrain' if mr else 'rftrain-abcdef'
    traces={}
    for fold in s.full['folds']:
        fx=prefix+'/'+fold+'/selections.json'
        for a in data('tracemask',fx):
            tag=(a['key'],a['arm'])
            assert tag not in traces
            traces[tag]=a
    assert len(traces)==len(s.rows)
    index={r['key']:r for r in s.index}
    result=[];first={}
    for row in s.rows:
        key,arm=row['key'],row['arm']
        meta=index[key]
        m=verify_record(row,traces.pop((key,arm)),meta)
        assert np.array_equal(first.setdefault(key,m[0]),m[0])
        if str(s.example['key'])==key:
            np.testing.assert_array_equal(s.example['mask' if arm=='active' else 'random'],m)
        result.append(dict(domain=dom,group=row['group'],key=key,arm=arm,frames=len(m),width=m.shape[1],
                           lines=meta['lines'],mandatory=meta['anchors'],**counts(m,meta['anchors'])))
    assert not traces
    byarm={arm:group_stats([r for r in result if r['arm']==arm],FIELDS) for arm in ('active','random')}
    return result,byarm


def run():
    series=[];units=[]
    for dom in DOMAINS:
        v,m=study(dom)
        series.extend(v)
        for arm,(g,s) in m.items():
            units.extend([dict(domain=dom,arm=arm,**r) for r in g])
            print(dom,arm,{k:round(v,4) for k,v in s.items()})
    save_csv('23_position_series.csv',series)
    save_csv('24_position_groups.csv',units)


if __name__=='__main__':run()
