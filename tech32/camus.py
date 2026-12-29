"""Optional reader-only adaptation using CAMUS four-chamber B-mode clips."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import struct
import sys
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from cognitive_ultrasound.field_mechanism import write_json
from tech30.pack import H, W, sha

CAMUS_SHA = "7bb4ae63acc9cae0dad6168843813d8e18bbcd2e11b8eb4440ecffafb0a2d4b5"


def read_nifti(data):
    with gzip.GzipFile(fileobj=data) as f:
        h = f.read(352)
        dim, w, height, n = struct.unpack_from('<4h', h, 40)
        dx, dy = struct.unpack_from('<2f', h, 80)
        offset, scale, bias = struct.unpack_from('<3f', h, 108)
        if (struct.unpack_from('<i', h)[0] != 348 or dim != 3 or h[344:347] != b'n+1'
                or struct.unpack_from('<2h', h, 70) != (16, 32) or not np.isclose(dx, dy)
                or not 10 <= n <= 42 or not 352 <= offset <= 65536):
            raise ValueError('unexpected CAMUS NIfTI layout')
        f.read(int(offset)-352)
        x = np.frombuffer(f.read(), '<f4').reshape(n, height, w)
        if scale:
            x = x*scale+bias
        if not np.isfinite(x).all() or x.min() < -1 or x.max() > 256:
            raise ValueError('unexpected CAMUS display range')
        return torch.from_numpy(np.clip(x/255., 0., 1.))


def polar(x):
    """Approximate the inverse scan conversion of a tightly cropped symmetric sector.

    Use only the exported frame dimensions. Reserve a two-pixel radial margin,
    leave out the apex and avoid sampling beyond the sector's angular support.
    """
    t, h, w = x.shape
    theta = np.arcsin((w-1)/(2*(h-1)))
    if not .44 < theta < 1.08:
        raise ValueError((w, h))
    half = min(np.deg2rad(37.5), theta-.007)
    a = torch.linspace(-float(half), float(half), W)[None]
    r = torch.linspace(3., h-3., H)[:, None]
    grid = torch.stack((r*a.sin()*(2/(w-1)), r*a.cos()*(2/(h-1))-1), -1)
    if float(grid.abs().max()) > 1.:
        raise ValueError('outside exported rectangle')
    y = F.grid_sample(x[:, None], grid[None].expand(t, -1, -1, -1), mode='bilinear',
                      align_corners=True)[:, 0]
    if not torch.isfinite(y).all() or float(y.std()) <= .005:
        raise ValueError('invalid conversion')
    return y, float(np.rad2deg(half))


def one(path, name, out):
    with zipfile.ZipFile(path) as z, z.open(name) as data:
        x = read_nifti(data)
    y, half = polar(x)
    key = Path(name).name.split('_')[0]
    dest = out/(key+'.npy')
    np.save(dest, y.numpy().astype('f2'), allow_pickle=False)
    return dict(key=key, source=name, width=W, height=H, frames=len(y), source_shape=list(x.shape),
                half_deg=half, black=float((y < .005).float().mean()), sha=sha(dest))


def prepare(out):
    torch.set_num_threads(1)
    path = Path(os.environ['T32_CAMUS'])
    if sha(path) != CAMUS_SHA:
        raise ValueError('CAMUS archive mismatch')
    with zipfile.ZipFile(path) as z:
        names = sorted(k for k in z.namelist() if '_4CH_' in k and k.endswith('_sequence.nii.gz'))
    if len(names) != 500 or len({Path(n).name.split('_')[0] for n in names}) != 500:
        raise ValueError('A4C inventory')
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(lambda n: one(path, n, out), names):
            rows.append(row)
            if len(rows) % 50 == 0:
                print('CAMUS', len(rows), flush=True)
    if sum(r['frames'] for r in rows) != 9964:
        raise ValueError('A4C frames')
    write_json(out/'index.json', rows)
    write_json(out/'ok.json', dict(source=CAMUS_SHA, frames=9964, cases=500,
               digest=sha(out/'index.json'), revision=os.environ['T32_REV'],
               mean_black=float(np.mean([r['black'] for r in rows])),
               purpose='reader-only adaptation, approximate B-mode rays, no RF'))


class Camus:
    def __init__(self, root, device):
        status = json.loads((root/'ok.json').read_text())
        if (status['digest'] != sha(root/'index.json') or status['source'] != CAMUS_SHA
                or status['revision'] != os.environ['T32_REV']):
            raise ValueError('bad CAMUS intermediate')
        self.rows = json.loads((root/'index.json').read_text())
        self.x = {}
        for r in self.rows:
            p = root/(r['key']+'.npy')
            if sha(p) != r['sha']:
                raise ValueError('bad polar file')
            self.x[r['key']] = torch.from_numpy(np.load(p, allow_pickle=False)).to(device)
        if len(self.x) != 500 or sum(map(len, self.x.values())) != 9964:
            raise ValueError('incomplete CAMUS intermediate')

    def batch(self, rows, device):
        xs = [self.x[r['key']] for r in rows]
        y = torch.nn.utils.rnn.pad_sequence(xs).float()
        return y[:, :, None], y, torch.tensor([len(x) for x in xs], device=device)


if __name__ == '__main__':
    prepare(Path(sys.argv[1]))
