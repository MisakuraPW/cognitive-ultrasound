"""Common geometry, locked window and cine output. No interpolated frames."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

ROOT = Path.home()/'casl'
BASE = ROOT/'datasets/Open-H-RF'


def record(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str))
    tmp.replace(path)


def display(x, ref, dr=60):
    if ref <= 0:
        raise ValueError('bad white level')
    return np.clip(1 + 20 / dr * np.log10(np.maximum(x / ref, 1e-8)), 0, 1)


def u8(x):
    return np.rint(np.clip(x, 0, 1)*255).astype('uint8')


class Fan:
    """Inverse scan conversion. Angles in radians, radii and pitch in metres."""
    def __init__(self, angles, r, width=560, height=400, extent=None):
        self.shape = (len(r), len(angles))
        if not (np.all(np.diff(angles)>0) and np.all(np.diff(r)>0) and r[0]>=0):
            raise ValueError("nonmonotone polar grid")
        R = extent or r[-1]
        pitch = max(R/(height-1), 2*R*np.sin(np.max(np.abs(angles)))/(width-1))
        x,z = np.meshgrid((np.arange(width)-(width-1)/2)*pitch,np.arange(height)*pitch)
        d,a = np.hypot(x,z),np.arctan2(x,z)
        self.valid = (a>=angles[0]) & (a<=angles[-1]) & (d>=r[0]) & (d<=r[-1])
        self.grid = np.array([np.interp(d,r,np.arange(len(r))),
                              np.interp(a,angles,np.arange(len(angles)))],dtype='f')
        self.pitch = float(pitch)

    def __call__(self, image):
        if image.shape!=self.shape:
            raise ValueError((image.shape,self.shape))
        y = map_coordinates(image,self.grid,order=1,mode='nearest')
        return np.where(self.valid,y,0)


def film(dst, series, fps, anchor):
    """Panes share frame indices and one locked window per path."""
    import imageio_ffmpeg
    n = len(series[0][1])
    h,w = 436*((len(series)+1)//2),1120
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    title = Image.new('L',(w,h))
    draw = ImageDraw.Draw(title)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf",18)
    except OSError:
        font = ImageFont.load_default()
    for j,(label,seq,grid) in enumerate(series):
        if len(seq)!=n:
            raise ValueError("mismatched clips")
        draw.text((j%2*560+10,j//2*436+7),label,font=font,fill=240)
    proc = subprocess.Popen([ff,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','gray',
                             '-s',f'{w}x{h}','-r',str(fps),'-i','-','-c:v','libx264',
                             '-threads','2','-preset','veryfast','-crf','15','-pix_fmt',
                             'yuv420p','-movflags','+faststart',str(dst)],stdin=subprocess.PIPE)
    try:
        for i in range(n):
            canvas = title.copy()
            for j,(_,seq,grid) in enumerate(series):
                a = seq[i]
                panel = Image.fromarray(u8(grid(a) if grid is not None else a))
                if grid is None:
                    s = min(560/panel.width,400/panel.height)
                    panel = panel.resize((round(s*panel.width),round(s*panel.height)),Image.Resampling.BILINEAR)
                canvas.paste(panel,(j%2*560+(560-panel.width)//2,j//2*436+32))
            if i==anchor:
                canvas.save(dst.with_suffix('.png'))
            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(dst)
    subprocess.run([ff,'-v','error','-xerror','-i',str(dst),'-f','null','-'],check=True)


def stats(x):
    # Display descriptors only. No diagnostic conclusions from these values.
    d = np.diff(x,axis=0)
    return dict(dark=float(np.mean(x<=0)),white=float(np.mean(x>=1)),
                median_depth=[float(np.median(y)) for y in np.array_split(x,4,axis=1)],
                change=float(np.abs(d).mean()),jump=float(np.max(np.abs(d.mean(axis=(1,2))))))


def finish(dest,meta):
    meta['files'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(dest.iterdir()) if p.is_file() and p.name!='done.json'}
    record(dest/'done.json',meta)


def complete(dest):
    if not (dest/'done.json').exists():
        return False
    meta = json.loads((dest/'done.json').read_text())
    return bool(meta['files']) and all((dest/f).is_file() and hashlib.sha256((dest/f).read_bytes()).hexdigest()==h
                                       for f,h in meta['files'].items())
