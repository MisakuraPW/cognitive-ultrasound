"""One-transmit receiver banks. No cross-angle ops or target-derived inputs."""
import csv
import os
import sys
import json
import time
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import h5py
from meas27.transfer_data import reduce_axis, rf_z, H_RF, public_files
from cognitive_ultrasound.field_mechanism import write_json

def geometry(x, angles, fs, fc, speed, initial, t0, samples, tue):
    """Pixel along each transmit ray. Absolute TX delay at the aperture centre.
    For Technion positions derive from the documented estimated sampling rate.
    Two plausible baseband phase conventions are retained for train-only selection.
    """
    x=np.asarray(x,np.float32)[None,None,:]
    a=np.asarray(angles,np.float32)[:,None,None]
    initial=np.asarray(initial,np.float32)[:,None,None]
    if not np.isfinite(x).all() or not np.isfinite(a).all() or not 0<fc<fs:
        raise ValueError('geometry')
    if not np.all(np.diff(a[:,0,0])>0) or not np.all(np.diff(x[0,0])>0):
        raise ValueError('expected ordered sector and array')
    # Native Technion axial grid. For TU/e use four subpixels per output bin,
    # covering the common depth interval with no dependence on the image values.
    n=640 if tue else 652
    tx0=np.mean(t0[:,len(x[0,0])//2-1:len(x[0,0])//2+1],axis=1)[:,None,None]
    t=np.linspace(16,2047,n,dtype=np.float32) if tue else np.arange(n,dtype=np.float32)
    depth=t[None,:,None]*speed/(2*fs)
    r=np.sqrt(np.maximum(0,depth**2+x**2-2*depth*x*np.sin(a)))
    delta=(r-depth)/speed
    q=t[None,:,None]+(delta+tx0-initial)*fs
    # f/1.5 receive aperture, nonzero at small depth, normalized over valid channels.
    valid=(q>=0)&(q<samples-1)
    aperture=np.maximum(depth/3,0.001)
    taper=np.maximum(0,1-np.abs(x)/aperture)*valid
    taper/=np.maximum(taper.sum(-1,keepdims=True),1.e-10)
    if np.any(taper.sum(-1)<.99):raise ValueError('empty receive aperture')
    lo=np.clip(q.astype(np.int32),0,samples-2)
    frac=np.clip(q-lo,0,1).astype('f')
    rot=np.exp(2j*np.pi*fc*delta).astype('complex64')
    return lo,frac,rot,taper.astype('f'),t.astype(np.int32)

def baseband(rf):
    # Fundamental TU/e track has a quarter-sampling-rate carrier. Symmetric
    # FIR gives analytic baseband, preserving IQ for fractional receive delays.
    from scipy.ndimage import convolve1d
    n=rf.shape[1]
    taps=np.arange(-8,9,dtype='f')
    h=np.sinc(taps*.25)*np.hamming(17)
    phase=np.array([1,-1j,-1,1j],np.complex64)[np.arange(n)%4]
    z=rf.astype('f')*phase[None,:,None]
    return convolve1d(z,(2*h/h.sum()).astype('f'),axis=1,mode='constant')

def receiver(x,geom,tue):
    lo,frac,rot,w,t=geom
    z=baseband(x[...,0]) if tue else (x[...,0]+1j*x[...,1]).astype('complex64')
    old=z[:,t,:]
    a=np.take_along_axis(z,lo,axis=1)
    a+=(np.take_along_axis(z,lo+1,axis=1)-a)*frac
    weighted=a*w
    plain=np.abs(old.mean(-1))
    inco=np.abs(old).mean(-1)
    kept=np.abs(weighted).sum(-1)
    # Steering phase is calibrated by train subjects only, never the held-out fold.
    aligned=weighted*rot
    plus=np.abs(aligned.sum(-1))
    minus=np.abs((weighted*rot.conj()).sum(-1))
    sub=np.abs(aligned.reshape(*lo.shape[:2],-1,8).sum(-1)).sum(-1)
    subm=np.abs((weighted*rot.conj()).reshape(*lo.shape[:2],-1,8).sum(-1)).sum(-1)
    bank=[rf_z(v) for v in (inco,plain,plus,minus,sub,subm,kept)]
    bank.extend([plus/(1+kept),minus/(1+kept),plain/(1+inco)])
    return reduce_axis(np.stack(bank).transpose(0,2,1),H_RF).clip(0,1).astype('f')

def pack(job):
    path,expected,key,group,dst,tue=job
    new=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(4*1024*1024),b''):new.update(part)
    if new.hexdigest()!=expected:raise ValueError('source integrity '+key)
    with h5py.File(path,'r') as f:
        track=f['tracks/track_0']
        if tue and track['label'][()] not in (b'focused_fund','focused_fund'):
            raise ValueError('track mismatch')
        raw=track['data/raw_data']
        s=track['scan']
        n,k,d,c,ch=raw.shape
        if (tue and raw.shape!=(100,80,2304,80,1)) or (not tue and raw.shape[1:]!=(140,680,64,2)):
            raise ValueError(raw.shape)
        fs,fc,speed=(float(s[q][()]) for q in ('sampling_frequency','demodulation_frequency','sound_speed'))
        if tue and not np.isclose(4*fc,fs):raise ValueError('unexpected carrier')
        geom=geometry(f['probe/probe_geometry'][:,0],s['polar_angles'][:],fs,fc,speed,
                      s['initial_times'][:],s['t0_delays'][:],d,tue)
        start=time.time()
        bank=np.stack([receiver(raw[t],geom,tue) for t in range(n)])
        # TU/e has no paired B-mode. All single-line DAS outputs are an explicit
        # retrospective reference. Prefix masking precedes every model operation.
        if tue:
            target=bank[:,2].copy()
        else:
            data=track['data/beamformed_data/values'][:]
            target=reduce_axis(rf_z(np.hypot(data[...,0],data[...,1])),H_RF)
            last=Path(os.environ['M27_ROOT'])/'rfpack'/(key+'_target.npy')
            np.testing.assert_array_equal(target,np.load(last))
        if not np.isfinite(bank).all() or not np.isfinite(target).all() or target.std()<.001:
            raise ValueError('degenerate receiver')
        np.save(dst/(key+'_obs.npy'),bank)
        np.save(dst/(key+'_target.npy'),target)
        meta=dict(key=key,group=group,frames=n,width=k,height=H_RF,source=path.name,
                  lines=10 if tue else 18,anchors=0,rx=c,fs=fs,fc=fc,speed=speed,sha256=expected,
                  target='focused_fund single-ray DAS (retrospective)' if tue else 'paired DAS',
                  saturation=float((target>=.9999).mean()),target_std=float(target.std()),
                  receiver_s=time.time()-start)
        write_json(dst/(key+'_info.json'),meta)
        return meta

def run(task,dst):
    tue=task=='tuepack'
    base=Path(os.environ['M27_EXTERNAL'])
    jobs=[]
    if tue:
        with Path('scripts/tue_files.csv').open() as f:
            for i in csv.DictReader(f):
                path=base/'Open-H-RF/TUe'/i['file']
                if path.stat().st_size!=int(i['size']):raise ValueError(path.name)
                jobs.append((path,i['tag'],path.stem,path.stem,dst,True))
    else:
        for i in public_files():
            if i['name'].endswith('.hdf5'):
                path=base/i['dir']/i['name']
                jobs.append((path,i['sha256'],path.stem,path.stem[0],dst,False))
    if len(jobs)!=(12 if tue else 25):raise ValueError('incomplete sources')
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for f in as_completed([pool.submit(pack,j) for j in jobs]):
            r=f.result();rows.append(r);print('packed',r['key'],len(rows),r['target_std'],flush=True)
    rows.sort(key=lambda v:v['key'])
    summary=dict(task=task,series=len(rows),groups=len(set(i['group'] for i in rows)),
                 frames=sum(i['frames'] for i in rows),rev=os.environ['M27_REV'])
    if summary['frames']!=(1200 if tue else 777):raise ValueError('coverage')
    write_json(dst/'index.json',rows);write_json(dst/'ok.json',summary);print(summary)

if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]))
