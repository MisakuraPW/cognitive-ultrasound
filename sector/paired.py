"""Synchronize already beamformed frames, without repeating channel processing."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.ndimage import map_coordinates

from .common import Fan, complete, display, film, finish, record


def relative(x, y):
    """Magnitude comparability after one global gain. No per-frame fitting."""
    x = np.asarray(x,dtype='d').reshape(-1)
    y = np.asarray(y,dtype='d').reshape(-1)
    xx, yy, xy = x@x, y@y, x@y
    if min(xx, yy) <= 0:
        return None
    scale = xy / yy
    corr = ((xy-len(x)*x.mean()*y.mean()) /
            max(1.e-25,np.sqrt(max(xx-len(x)*x.mean()**2,0)*max(yy-len(y)*y.mean()**2,0))))
    return dict(r=float(corr),gain=float(scale),
                raw_rel=float(np.sqrt(max(0,xx+yy-2*xy)/xx)),
                calibrated_rel=float(np.sqrt(max(0,xx-scale*xy)/xx)))


def regrid(image,r,a,rr,aa):
    if (image.shape[1:]!=(len(r),len(a)) or
        not np.all(np.diff(a)>0) or not np.all(np.diff(r)>0) or
        rr[0]<r[0] or rr[-1]>r[-1] or aa[0]<a[0] or aa[-1]>a[-1]):
        raise ValueError("invalid common support")
    q = np.meshgrid(np.interp(rr,r,np.arange(len(r))),np.interp(aa,a,np.arange(len(a))),
                    indexing="ij")
    return np.stack([map_coordinates(frame,q,order=1,mode="nearest") for frame in image])


def support(axes):
    lo = max(x[0] for x in axes)
    hi = min(x[-1] for x in axes)
    spacing = max(np.median(np.diff(x)) for x in axes)
    if hi<=lo or spacing<=0:
        raise ValueError("disjoint grids")
    return np.linspace(lo,hi,int(np.floor((hi-lo)/spacing))+1)


def shifts(x,y,rr):
    """Offsets are diagnostic only. Report a depth-by-angle table as well."""
    bands = []
    trim = min(30,round(.0035/np.median(np.diff(rr))))
    for rows in np.array_split(np.arange(trim,len(rr)-trim),3):
        row = []
        for cols in np.array_split(np.arange(x.shape[2]),3):
            def cut(v,k):
                return v[::4,rows[0]+k:rows[-1]+1+k,cols[0]:cols[-1]+1]
            vals = [relative(cut(x,0),cut(y,k)) for k in range(-trim,trim+1)]
            peak = max(range(len(vals)),key=lambda i: -2 if vals[i] is None else vals[i]['r'])
            row.append(dict(at_zero=vals[trim],peak=vals[peak],
                            lag_mm=float((peak-trim)*np.median(np.diff(rr))*1000),
                            peak_at_edge=peak in (0,len(vals)-1)))
        bands.append(row)
    return bands


def get_inputs(base, name):
    folders = [base/name,*sorted(base.glob(name+'-r[0-9]*'))]
    ready = [v for v in folders if (v/'ok.json').is_file()]
    if len(ready)!=1:
        raise ValueError((name,ready))
    return ready[0]


def pair(out, folders, key, tech):
    dest = out/key
    if complete(dest):
        return json.loads((dest/'done.json').read_text())
    dest.mkdir(exist_ok=True)
    first = folders[0]/key
    entries = [json.loads((d/key/'done.json').read_text()) for d in folders]
    if len({(d['frames'],d['source_sha256_m28'],d['anchor'],d['key']) for d in entries})!=1:
        raise ValueError('clip mismatch')
    if not tech and any(m['track']!='focused_fund' for m in entries[1:]):
        raise ValueError('unpaired recording')
    with np.load(first/'native.npz') as p:
        r,a=p['r'],p['angles']
        imgs=[('Paired DAS' if tech else 'Legacy single-ray',np.abs(p['iq']),r,a)]
    if tech:
        iq = np.load(first/'m28_phase_iq.npy',mmap_mode='r')
        # M28 does not know the paired depth origin. Keep its own nominal grid.
        rn = np.arange(iq.shape[-2])*entries[0]['c']/(2*entries[0]['fs'])
        imgs += [(k,np.abs(v),rn,a) for k,v in zip(['M28 + phase','M28 - phase'],iq)]
    for d in folders[1:]:
        e=d/key
        with np.load(e/'coords.npz') as p:
            imgs.append((d.name,np.load(e/'linear.npy',mmap_mode='r'),p['r'],p['angles']))
    rr = support([v[2] for v in imgs])
    aa = support([v[3] for v in imgs])
    common = {name:regrid(data,z,theta,rr,aa) for name,data,z,theta in imgs}
    ref_name = imgs[0 if tech else 1][0]
    x=common[ref_name]
    results = {}
    for name,y in common.items():
        if name!=ref_name:
            results[name] = dict(linear=relative(x,y),bands=shifts(x,y,rr))
    # One white level per reconstruction, locked for this entire sequence.
    white = {k:float(np.percentile(y,99.9)) for k,y in common.items()}
    views = {k:display(v,white[k]) for k,v in common.items()}
    f = Fan(aa,rr)
    panes = [(k+'  / 60 dB',v,f) for k,v in views.items()]
    if not tech:
        diff = np.abs(views[imgs[1][0]]-views[imgs[2][0]])
        panes.append(('Joint vs ray |display difference| x 3',np.minimum(3*diff,1),f))
    film(dest/'paired.mp4',panes,entries[0]['display_fps'],entries[0]['anchor'])
    np.savez(dest/'support.npz',r=rr,angles=aa,valid=f.valid)
    info = dict(key=key,frames=len(x),ref=ref_name,white=white,common_shape=list(x.shape),
                nominal_depth_mm=(rr[[0,-1]]*1000).tolist(),angle_rad=aa[[0,-1]].tolist(),
                inputs=[str(d) for d in folders],depth_source=entries[0]['depth_grid'],
                agreement=results)
    finish(dest,info)
    print('PAIRED', key, {k:round(v['linear']['r'],4) for k,v in results.items()},flush=True)
    return info


def run(task,out):
    tech = task=='pair-tech'
    names = ['tech','zea-tech'] if tech else ['tue','zea-fund','zea-ray']
    folders = [get_inputs(out.parent,n) for n in names]
    keys=sorted(v.parent.name for v in folders[0].glob('*/done.json'))
    rows=[pair(out,folders,k,tech) for k in keys]
    n=sum(q['frames'] for q in rows)
    if (len(keys),n)!=((25,777) if tech else (12,1200)):
        raise ValueError('missing clips')
    by_method={}
    for name in rows[0]['agreement']:
        val = np.asarray([m['agreement'][name]['linear']['r'] for m in rows])
        by_method[name]=dict(median_r=float(np.median(val)),min_r=float(val.min()),max_r=float(val.max()))
    info = dict(task=task,clips=len(keys),frames=n,ref=rows[0]['ref'],per_clip=by_method)
    record(out/'ok.json',info)
    print('AGREEMENT',info,flush=True)


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
