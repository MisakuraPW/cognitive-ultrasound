"""Manifest checks, transfer audit and per-frame EchoNet scalar observables."""
import os, json, sys, time, csv, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import xml.etree.ElementTree as ET
import h5py
import numpy as np
from cognitive_ultrasound.field_mechanism import lock, read, write_json, NAMES

def public_files():
    with Path(__file__).with_name("public.csv").open() as f:
        return list(csv.DictReader(f))

def extract(path):
    a = read(path)
    # All angular positions, no angular pooling. Three contrast probes, plus broad intensity.
    def mean(i,j):
        return a[:,i:j].mean(1)
    return np.stack([.5*(mean(i,i+12)-mean(i+12,i+24)) for i in (16,40,64)] +
                    [mean(40,64)],axis=1)

def cache(out):
    data=Path(os.environ['M27_ECHO'])
    names,info,sig=lock()
    count={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for k in NAMES:
            dest=out/(k+'.npy')
            m=np.lib.format.open_memmap(dest,mode='w+',dtype='<f4',shape=(info[k]['frames'],4,112))
            lengths=[]; n=0
            for a in pool.map(extract,[data/k/x for x in names[k]],chunksize=5):
                m[n:n+len(a)]=a; lengths.append(len(a)); n+=len(a)
                if len(lengths)%1000==0: print(k,len(lengths),n,flush=True)
            if n!=len(m) or min(lengths)<4: raise ValueError(k)
            m.flush(); del m
            np.save(out/(k+'_n.npy'),np.asarray(lengths,np.int32))
            count[k]=[len(lengths),n]
            print(k,count[k],flush=True)
    return dict(split=sig,counts=count)

def mri_meta(f):
    # ISMRMRD. No free text, IDs or clinical metadata are exported.
    root=ET.fromstring(f['dataset/xml'][0])
    for child in root.iter(): child.tag=child.tag.split('}')[-1]
    enc=root.find('encoding')
    def val(tag,n=0):
        return int(enc.findtext(tag,default=str(n)))
    def limit(k): return 1+val('encodingLimits/'+k+'/maximum')
    data=f['dataset/data']
    pt=any(u.findtext('name')=='PilotTone' and u.findtext('value')=='1' for u in root.findall('.//userParameterLong'))
    return dict(kx=val('encodedSpace/matrixSize/x'), ky=limit('kspace_encoding_step_1'),
        kyc=val('encodingLimits/kspace_encoding_step_1/center'),reconX=val('reconSpace/matrixSize/x'),
        reconY=val('reconSpace/matrixSize/y'),kz=val('encodedSpace/matrixSize/z'),
        ky0=val('encodingLimits/kspace_encoding_step_1/minimum'),slices=limit('slice'),
        ncoil=int(root.findtext('acquisitionSystemInformation/receiverChannels','0')),
        phases=limit('phase'),sets=limit('set'),rep=limit('repetition'),avg=limit('average'),
        readouts=len(data),pilot=pt)
def describe(p):
    name=p.name
    if name.endswith(".hdf5"):
        with h5py.File(p) as f:
            t=f['tracks/track_0/data']
            raw=t['raw_data']; bf=t['beamformed_data/values']
            if tuple(raw.shape[1:])!=(140,680,64,2) or bf.shape[2:]!=(140,2) or len(raw)!=len(bf):
                raise ValueError(name)
            return dict(frames=len(raw),depth=bf.shape[1],raw_chunk=raw.chunks,bf_chunk=bf.chunks,
                        raw_dtype=str(raw.dtype),bf_dtype=str(bf.dtype))
    with h5py.File(p) as f:
        meta=mri_meta(f)
        d=f['dataset/data']
        head=d[0]['head']
        for k in ('number_of_samples','active_channels','center_sample','flags'):
            meta[k]=int(head[k])
        meta['line_floats']=int(d[0]['data'].size)
        return meta

def inventory(out):
    base=Path(os.environ['M27_EXTERNAL'])
    reports={}; failures=[]
    for r in public_files():
        x=base/r['dir']/r['name']
        try:
            if x.stat().st_size != int(r['bytes']): raise ValueError('size mismatch')
            s=describe(x)
            reports[x.name]=s
            if len(reports)%20==0: print('headers',len(reports))
        except Exception as e:
            failures.append([x.name,str(e)])
    write_json(out/'metadata.json',reports)
    print('sample',next((i for k,i in reports.items() if k.endswith('.h5')),{}))
    print('failures',failures)
    if failures: raise ValueError('header or size error')
    return {'files':len(reports),'rf_frames':sum(i.get('frames',0) for i in reports.values()),
            'mr_slices':sum(i.get('slices',0) for i in reports.values())}

if __name__=='__main__':
    task,out=sys.argv[1],Path(sys.argv[2])
    start=time.time()
    r={'inventory':inventory,'echo':cache}[task](out)
    r.update(seconds=time.time()-start,commit=os.environ['M27_REV'])
    write_json(out/'ok.json',r)
    print(r)
