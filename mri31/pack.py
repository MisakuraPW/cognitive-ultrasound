"""A shared, unscaled complex64 cache. No target or full-cine statistic is fed to inference."""
import os, sys, json, time, hashlib, xml.etree.ElementTree as ET
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import h5py
import numpy as np
from meas27.inputs import public_files, mri_meta
from meas27.transfer_data import split_mr, ifft

def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix('.new')
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False))
    tmp.replace(path)

def hybrid(lines, kx, nx, center, pilot):
    # OCMR reader: individual ADC train, pre/post zero padding, no ky mixing.
    n = lines.shape[-1]
    if not 0 < nx <= kx or not 0 < n <= kx:
        raise ValueError((kx, nx, n))
    if pilot:
        lines = lines.copy()
        lines[..., [0, 1, 2, -1]] = 0
    if n != kx:
        lo = kx-n if center*2 < kx else 0
        if center and center + lo != kx//2:
            raise ValueError(('readout alignment', center, n, kx))
        padded = np.zeros((*lines.shape[:-1], kx), np.complex64)
        padded[..., lo:lo+n] = lines
        lines = padded
    start = (kx-nx)//2
    return ifft(lines,-1)[...,start:start+nx]

def convert(arg):
    row, out, split = arg
    p = Path(os.environ['M31_DATA'])/row['dir']/row['name']
    if p.stat().st_size != int(row['bytes']):
        raise ValueError(p.name)
    with h5py.File(p) as f:
        meta = mri_meta(f)
        c,t,w,x,s,a = [meta[k] for k in ('ncoil','phases','ky','reconX','slices','avg')]
        if (meta['kyc'],meta['ky0'],meta['sets'],meta['rep'],meta['kz']) != (w//2,0,1,1,1):
            raise ValueError(meta)
        xml = ET.fromstring(f['dataset/xml'][0])
        for node in xml.iter():
            node.tag = node.tag.split('}')[-1]
        def numeric(name):
            try: return float(xml.findtext(name))
            except (TypeError,ValueError): return None
        geom = {k:numeric('encoding/'+tag) for k,tag in
                [('fov_y','encodedSpace/fieldOfView_mm/y'),('fov_x','reconSpace/fieldOfView_mm/x')]}
        geom['tr'] = numeric('sequenceParameters/TR')
        counts = np.zeros((s,t,w),dtype=np.int16)
        slots = np.zeros((s,t,w,a),dtype=np.bool_)
        keys = [f'{p.stem}_s{i:02d}' for i in range(s)]
        arrays = [np.lib.format.open_memmap(out/(key+'.partial'),mode='w+',dtype=np.complex64,
                  shape=(t,a,c,x,w)) for key in keys]
        dat = f['dataset/data']
        dropped = 0
        for i in range(0,len(dat),64):
            groups = {}
            for z in dat[i:i+64]:
                h = z['head']
                if int(h['flags']) & ((1<<18)|(1<<19)|(1<<22)|(1<<23)):
                    dropped += 1
                    continue
                ix = h['idx']
                sl,ph,j,v = map(int,[ix['slice'],ix['phase'],ix['kspace_encode_step_1'],ix['average']])
                n = int(h['number_of_samples'])
                if int(h['active_channels'])!=c or slots[sl,ph,j,v]:
                    raise ValueError((p.name, sl,ph,j,v,'coil count or repeated index'))
                slots[sl,ph,j,v] = True
                counts[sl,ph,j] += 1
                raw = np.asarray(z['data'],dtype=np.float32).reshape(c,n,2)
                groups.setdefault((n,int(h['center_sample'])),[]).append(
                    ((sl,ph,j,v),raw[...,0]+1j*raw[...,1]))
            for (_,center), group in groups.items():
                y = hybrid(np.stack([z[1] for z in group]), meta['kx'],x,center,meta['pilot'])
                if not np.isfinite(y).all(): raise ValueError((p.name,'nonfinite'))
                for ((sl,ph,j,v),_),line in zip(group,y):
                    arrays[sl][ph,v,:,:,j] = line
        if not slots.all() or not (counts==a).all(): raise ValueError((p.name,'incomplete'))
        result = []
        for u,key in enumerate(keys):
            data = arrays[u]
            data.flush()
            if not np.max(np.abs(data[0]))>0: raise ValueError(key)
            result.append(dict(key=key,source=p.name,group=p.stem,view=row['view'],
                scanner=row['scanner'],split=split,frames=t,width=w,height=x,coils=c,
                averages=a,geometry=geom,encoding=meta,dropped=dropped,bytes=data.nbytes))
        del data,arrays
        for key in keys: (out/(key+'.partial')).replace(out/(key+'.npy'))
        return result

def main(out):
    start = time.monotonic()
    files = [r for r in public_files() if r['dir']=='OCMR/fs' and r['name'].endswith('.h5')]
    parts = split_mr(files)
    if len(files)!=165 or Counter(parts.values())!=dict(train=110,val=28,test=27):
        raise ValueError('split mismatch')
    index = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,rows in enumerate(pool.map(convert,[(r,out,parts[r['name']]) for r in files])):
            index.extend(rows)
            if not i%5: print('native',i+1,len(index),round(time.monotonic()-start,2))
    index.sort(key=lambda r:r['key'])
    if len(index)!=279 or sum(r['frames'] for r in index)!=6190:
        raise ValueError('unexpected coverage')
    dump(out/'index.json',index)
    info = dict(files=len(files),slices=len(index),phases=sum(i['frames'] for i in index),
            splits=Counter(r['split'] for r in index),seconds=time.monotonic()-start,
            bytes=sum(r['bytes'] for r in index),index_sha=hashlib.sha256((out/'index.json').read_bytes()).hexdigest(),
            rev=os.environ['M31_REV'])
    dump(out/'ok.json',info)
    print(info)

if __name__=='__main__': main(Path(sys.argv[1]))
