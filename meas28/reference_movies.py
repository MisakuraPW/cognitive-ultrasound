"""Export short, unlabelled reference movies for local inspection on SEU."""
from pathlib import Path
import hashlib
import json
import subprocess
import h5py
import numpy as np
import imageio_ffmpeg

def grappa(z, acs):
    """Calibrate two missing offsets between consecutive acquired lines."""
    n = z.shape[2]
    energy = np.linalg.norm(z[0].transpose(1,0,2).reshape(n,-1),axis=1)
    keep = np.flatnonzero(energy > energy.max()*1e-7)
    print("acquired ky", keep, flush=True)
    assert len(keep) >= n//3-2 and np.all(np.diff(keep)==3)
    def design(data, idx):
        pairs = np.concatenate([data[:,:,idx],data[:,:,idx+3]],axis=1)
        return np.concatenate([np.roll(pairs,d,axis=-1) for d in range(-2,3)],axis=1)
    idx = np.arange(acs.shape[2]-3)
    a = design(acs,idx).transpose(1,0,2,3).reshape(10*z.shape[1],-1)
    b = np.concatenate([acs[:,:,idx+j] for j in (1,2)],axis=1)
    b = b.transpose(1,0,2,3).reshape(2*z.shape[1],-1)
    gram = a @ a.conj().T
    gram += 0.001*np.trace(gram).real/len(gram)*np.eye(len(gram))
    w = np.linalg.solve(gram, a @ b.conj().T).conj().T
    result = z.copy()
    for t in range(len(z)):
        v = design(z[t:t+1],keep[:-1])[0]
        pred = (w @ v.reshape(len(gram),-1)).reshape(2,z.shape[1],len(keep)-1,-1)
        for j in range(2):
            result[t][:,keep[:-1]+j+1] = pred[j]
    return result

def cine(path):
    with h5py.File(path) as f:
        k = f["Recon_ks"]
        assert k.shape == (15, 10, 30, 162, 512)
        a = k[:, 5]
    with h5py.File(path.with_name("cine_sax_calib.mat")) as f:
        b = f['Calib'][::5,5]
    z = grappa(a["real"] + 1j * a["imag"], b["real"] + 1j * b["imag"])
    axes = (-2, -1)
    coils = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(z, axes=axes)), axes=axes)
    return np.linalg.norm(coils, axis=1)[:, :, 128:384]

def export(name, a, fps):
    assert a.ndim == 3 and np.isfinite(a).all() and len(a) > 2
    lo, hi = np.percentile(a, [0.5, 99.9])
    assert hi > lo
    x = np.clip((a-lo)*255/(hi-lo),0,255).astype('uint8')
    n,h,w = x.shape
    fn = Path(name+'.mp4')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-f','rawvideo',
                    '-pix_fmt','gray','-s',f'{w}x{h}','-r',str(fps),'-i','-',
                    '-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-c:v','libx264',
                    '-preset','slow','-threads','2','-crf','24','-pix_fmt','yuv420p',
                    '-movflags','+faststart','-n',str(fn)],input=x.tobytes(),check=True)
    return dict(name=name,shape=[n,h,w],fps=fps,window=[float(lo),float(hi)],
                size=fn.stat().st_size,sha256=hashlib.sha256(fn.read_bytes()).hexdigest())

if __name__ == '__main__':
    root = Path.home()/'casl'
    records=[]
    for name,path,fps in [('Technion','meas28/techpack/a1',20),
                          ('TUe','meas28/tuepack/subject-001',36),
                          ('OCMR','meas27/mrpack/fs_0075_1_5T_s00',24)]:
        if not Path(name+".mp4").exists():
            records.append(export(name,np.load(root/'jobs'/(path+'_target.npy')),fps))
    records.append(export('CMR_Cine',cine(root/'datasets/CMRxRecon2023/TrainingSet/TrainingSet/P004/cine_sax_ks.mat'),12))
    Path('grappa.json').write_text(json.dumps(records))
    print(records)
