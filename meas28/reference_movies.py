"""Export short, unlabelled reference movies for local inspection on SEU."""
from pathlib import Path
import hashlib
import json
import subprocess
import h5py
import numpy as np
import imageio_ffmpeg

def cine(path):
    with h5py.File(path) as f:
        k = f["Recon_ks"]
        assert k.shape == (15, 10, 30, 162, 512)
        a = k[:, 5]
    z = a["real"] + 1j * a["imag"]
    axes = (-2, -1)
    coils = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(z, axes=axes)), axes=axes)
    return np.linalg.norm(coils, axis=1)[:, :, 128:384].transpose(0, 2, 1)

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
        records.append(export(name,np.load(root/'jobs'/(path+'_target.npy')),fps))
    records.append(export('CMRxRecon',cine(root/'datasets/CMRxRecon2023/TrainingSet/TrainingSet/P004/cine_sax_ks.mat'),12))
    Path('movies.json').write_text(json.dumps(records))
    print(records)

