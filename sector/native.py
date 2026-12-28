"""Read full clips. Check native DAS against cached M28 before display."""
import sys
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from PIL import Image
from meas28.acoustics import geometry, baseband, rf_z, reduce_axis
from .common import ROOT, BASE, Fan, complete, display, film, finish, record, stats, u8


def beam(raw, geom, tue):
    lo,frac,rot,w,_ = geom
    z = baseband(raw[...,0]) if tue else (raw[...,0]+1j*raw[...,1]).astype("complex64")
    a = np.take_along_axis(z,lo,1)
    a += frac*(np.take_along_axis(z,lo+1,1)-a)
    b = a*w
    return np.stack([(b*phase).sum(-1).T for phase in (rot,rot.conj())])


def ordered_r(coords, a, fallback):
    if coords is None:
        return fallback,'estimated'
    if coords.shape != (len(fallback),len(a),3) or not np.isfinite(coords).all():
        raise ValueError('invalid coordinate tensor')
    for j,c in enumerate([np.linalg.norm(coords,axis=-1), *np.moveaxis(coords,-1,0)]):
        r = np.median(c,axis=1)
        if (np.all(np.diff(r)>0) and np.min(r)>=0 and .02<r[-1]<.3
                and np.max(np.abs(c-r[:,None]))<1e-5):
            return r,('paired_xyz_norm' if not j else 'paired_component_'+str(j-1))
    return fallback,'estimated_unrecognized_grid'


def compare(ref, other):
    # Unregistered envelope comparison. Lag is diagnostic, not applied to the score.
    x,y = ref.ravel().astype('d'),other.ravel().astype('d')
    k = float((x@y)/(y@y+1.e-20))
    xx,yy = ref[::4,::2,::3],other[::4,::2,::3]
    def corr(a,b):
        a=a-a.mean();b=b-b.mean()
        return float((a*b).mean()/(a.std()*b.std()+1e-20))
    profile = [corr(xx[:,12:-12],yy[:,12+i:len(yy[0])-12+i]) for i in range(-12,13)]
    return dict(scale=k,correlation=corr(x,y),relative_error=float(np.linalg.norm(x-y)/np.linalg.norm(x)),
                scaled_relative_error=float(np.linalg.norm(x-k*y)/np.linalg.norm(x)),
                offset_rows=2*(int(np.argmax(profile))-12),profile=profile)


def render(dest,key,r,a,env,old,tue,candidates):
    anchor = 8 if key=='c1' else 0
    fps = 33 if tue else 20
    lo,hi = np.percentile(old,[.5,99.9]).tolist()
    low_r = reduce_axis(r[:,None],160).ravel()
    low = Fan(a,low_r,extent=float(r[-1]))
    dense = Fan(a,r)
    def legacy(y):
        return np.clip((y-lo)/(hi-lo),0,1)
    base = (legacy(old)*255).astype('uint8')/255.
    orig = legacy(rf_z(env))
    ref = float(np.percentile(env,99.9))
    new = display(env,ref)
    film(dest/'display.mp4',[('A0   Legacy / polar',base,None),
        ('A1   Same 160 rows / sector',base,low),
        ('A2   Dense / matched window',orig,dense),
        ('A3   Dense / 60 dB',new,dense)],fps,anchor)
    film(dest/'window.mp4',[(str(db)+' dB',display(env,ref,db),dense)
                             for db in (40,50,60,70)],fps,anchor)
    Image.fromarray(u8(dense(new[anchor]))).save(dest/'sector.png')
    Image.fromarray(u8(new[:,:,len(a)//2].T)).save(dest/'M.png')
    m=dict(display_fps=fps,fps_source='approximate' if tue else 'preview',
           ref_amplitude=ref,old_window=[lo,hi],pitch_m=dense.pitch,angle_range_rad=a[[0,-1]].tolist(),
           radial_m=r[[0,-1]].tolist(),anchor=anchor,
           intensity={str(db):stats(display(env,ref,db)) for db in (40,50,60,70)})
    alt = legacy(rf_z(reduce_axis(env,160)))
    m['mae_reorder_mean_log']=float(np.mean(np.abs(alt-legacy(old))))
    if candidates is not None:
        m['phase_comparison']={}
        panels=[('Paired DAS',new,dense)]
        for name,v in zip(['positive','negative'],candidates):
            amp = np.abs(v)
            m['phase_comparison'][name]=compare(env,amp)
            panels.append((name+' IQ / own white',display(amp,np.percentile(amp,99.9)),dense))
        panels.append(('Paired / polar',new,None))
        film(dest/'phase.mp4',panels,fps,anchor)
    return m


def clip(args):
    out,tue,row = args
    key = row['key']
    dest = out/key
    if complete(dest):
        return json.loads((dest/'done.json').read_text())['frames']
    dest.mkdir(exist_ok=True)
    m28 = ROOT/'jobs/meas28'/('tuepack' if tue else 'techpack')
    old = np.load(m28/(key+'_target.npy'))
    with h5py.File(BASE/('TUe' if tue else 'Technion')/(key+'.hdf5'),'r') as f:
        tr = f['tracks/track_0']
        if tue and tr['label'][()] not in (b'focused_fund','focused_fund'):
            raise ValueError('track')
        raw,s = tr['data/raw_data'],tr['scan']
        a = s['polar_angles'][:]
        fs,fc,c = [float(s[k][()]) for k in ['sampling_frequency','demodulation_frequency','sound_speed']]
        geom = geometry(f['probe/probe_geometry'][:,0],a,fs,fc,c,
                        s['initial_times'][:],s['t0_delays'][:],raw.shape[2],tue)
        calc = np.stack([beam(raw[i],geom,tue) for i in range(len(raw))],axis=1)
        if tue:
            iq = calc[0]
            r = np.linspace(16,2047,640)*c/(2*fs)
            grid = 'M28 index 16..2047'
        else:
            obj = tr['data/beamformed_data']
            xy = obj['coordinates'][:] if 'coordinates' in obj else None
            v = obj['values'][:]
            iq = v[...,0]+1j*v[...,1]
            r,grid = ordered_r(xy,a,np.arange(iq.shape[1])*c/(2*fs))
            if xy is not None:
                np.save(dest/'paired_coordinates.npy',xy)
            np.save(dest/'m28_phase_iq.npy',calc)
    env = np.abs(iq)
    if not np.isfinite(env).all() or env.std()<1e-7:
        raise ValueError('invalid amplitude')
    rec = reduce_axis(rf_z(env),160)
    delta = float(np.max(np.abs(rec-old)))
    if delta>1.e-4:
        raise ValueError(('legacy mismatch',key,delta))
    np.savez(dest/'native.npz',iq=iq,r=r,angles=a)
    info = render(dest,key,r,a,env,old,tue,None if tue else calc)
    meta = dict(key=key,source_sha256_m28=row['sha256'],frames=len(env),depth_grid=grid,
                old_max_error=delta,shape=list(env.shape),fs=fs,fc=fc,c=c,**info)
    finish(dest,meta)
    print('OK',key,grid,delta,flush=True)
    return len(env)


def run(task,out):
    tue = task=='tue'
    rows = json.loads((ROOT/'jobs/meas28'/(task+'pack')/'index.json').read_text())
    first = ['subject-001','subject-002','subject-012'] if tue else ['a1','c1']
    rows.sort(key=lambda v:first.index(v['key']) if v['key'] in first else 10)
    with ProcessPoolExecutor(3) as pool:
        count = sum(pool.map(clip,[(out,tue,r) for r in rows]))
    if (len(rows),count)!=((12,1200) if tue else (25,777)):
        raise ValueError('coverage')
    record(out/'ok.json',dict(task=task,frames=count,clips=len(rows)))

if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
