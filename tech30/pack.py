"""Verify the existing native-IQ cache against every published beamformed ray."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import sys

import h5py
import numpy as np
import torch

from cognitive_ultrasound.field_mechanism import write_json
from meas27.inputs import public_files
from meas28.mrbench import cold

H, W = 652, 140
BUDGETS = (18, 35)
GROUPS = 'abcdef'
SOURCE = 'tracks/track_0/data/beamformed_data/values'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for p in iter(lambda: f.read(8 << 20), b''):
            h.update(p)
    return h.hexdigest()


def first_lines():
    m = cold(W, min(BUDGETS), False)
    for k in BUDGETS:
        if not (cold(W, k, False) | ~m).all():
            raise ValueError('incompatible calibration')
    return m.numpy()


def white(iq):
    # Per-loop gain depends exclusively on the first *observed* 18 rays, even at K=35.
    z = iq[0][:, first_lines()]
    value = float(np.percentile(np.hypot(z[..., 0], z[..., 1]), 99.9)) * 1.25
    if not np.isfinite(value) or value <= 0:
        raise ValueError('invalid cold exposure')
    return value


def display(env, level):
    return np.clip(1. + np.log10(np.maximum(env / level, 1.e-3)) / 3., 0., 1.).astype('f')


def read_cache(path):
    with np.load(path, allow_pickle=False) as data:
        z = data['iq']
        if z.dtype.kind != 'c':
            raise ValueError('expected complex DAS')
        return np.stack((z.real, z.imag), axis=-1).astype('f', copy=False)


def pack_one(row, root, cache):
    path = root / row['name']
    key = path.stem
    if path.stat().st_size != int(row['bytes']) or sha(path) != row['sha256']:
        raise ValueError('source digest mismatch ' + key)
    with h5py.File(path, 'r') as f:
        d = f[SOURCE]
        n = d.shape[0]
        tr = f['tracks/track_0']
        if d.shape != (n, H, W, 2) or tr['data/raw_data'].shape != (n, W, 680, 64, 2):
            raise ValueError((key, d.shape))
        theta = tr['scan/polar_angles'][:].reshape(-1)
        if theta.size != W or not (np.all(np.diff(theta) > 0) or np.all(np.diff(theta) < 0)):
            raise ValueError('angular order ' + key)
        iq = d[:].astype('f', copy=False)
    if not np.isfinite(iq).all() or n < 9:
        raise ValueError(key)
    file = cache / key / 'native.npz'
    if not np.array_equal(read_cache(file), iq):
        raise ValueError('cached IQ does not match the paired DAS ' + key)
    level = white(iq)
    a = display(np.hypot(iq[..., 0], iq[..., 1]), level)
    if a.std() < 1.e-3:
        raise ValueError('degenerate DAS ' + key)
    return dict(key=key, group=key[0], source=path.name, frames=n, width=W, height=H, anchors=0,
                source_sha256=row['sha256'], cache_sha256=sha(file), white=level,
                saturated=float(np.mean(a >= 1.)), black=float(np.mean(a <= 1.e-6)),
                angles=theta.tolist())


def pack(dst):
    inputs = [r for r in public_files() if r['dir'] == 'Open-H-RF/Technion']
    root = Path(os.environ['TECH_DATA'])
    cache = Path(os.environ['TECH_CACHE'])
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(lambda r: pack_one(r, root, cache), inputs))
    n = sum(r['frames'] for r in rows)
    if len(set(r['key'] for r in rows)) != 25 or n != 777 or set(r['group'] for r in rows) != set(GROUPS):
        raise ValueError(('incomplete Technion', len(rows), n))
    write_json(dst / 'index.json', rows)
    status = dict(series=len(rows), frames=n, groups=GROUPS, shape=[H, W], source=SOURCE,
                  cached_bytes=sum((cache / r['key'] / 'native.npz').stat().st_size for r in rows),
                  cache=str(cache), new_iq_bytes=0,
                  calibration_columns=np.flatnonzero(first_lines()).tolist(), dynamic_range_db=60,
                  white='1.25 * P99.9 of the common observed lines of frame zero',
                  digest=sha(dst / 'index.json'), revision=os.environ['M27_REV'])
    print('PACK', status, 'max saturation', max(r['saturated'] for r in rows), flush=True)
    write_json(dst / 'ok.json', status)


def encode(iq, level):
    # Only pointwise transforms. The policy never sees these tensors until after masking.
    env = np.hypot(iq[..., 0], iq[..., 1])
    a = display(env, level)
    scale = a / np.maximum(env, 1.e-20)
    return np.stack((a, iq[..., 0]*scale, iq[..., 1]*scale), axis=1)


class Bank:
    def __init__(self, root, k, device):
        self.root = root
        self.device = device
        index = root / 'index.json'
        ok = json.loads((root / 'ok.json').read_text())
        if k not in BUDGETS or ok['digest'] != sha(index) or ok['revision'] != os.environ['M27_REV']:
            raise ValueError('wrong data revision')
        self.rows = [dict(r, lines=k) for r in json.loads(index.read_text())]
        self.x = {}
        for r in self.rows:
            key = r['key']
            path = Path(os.environ['TECH_CACHE']) / key / 'native.npz'
            if sha(path) != r['cache_sha256']:
                raise ValueError('corrupt replay ' + key)
            iq = read_cache(path)
            if iq.shape != (r['frames'], H, W, 2) or not np.isclose(white(iq), r['white']):
                raise ValueError('calibration ' + key)
            self.x[key] = torch.from_numpy(encode(iq, r['white'])).to(device)
        if len(self.x) != 25 or sum(map(len, self.x.values())) != 777:
            raise ValueError('wrong bank size')

    def __truediv__(self, name):
        return self.root / name

    def batch(self, rows, device):
        if self.device != device:
            raise ValueError('wrong device')
        arrays = [self.x[r['key']] for r in rows]
        lens = torch.tensor([len(v) for v in arrays], device=device)
        x = torch.nn.utils.rnn.pad_sequence(arrays) if len(arrays) > 1 else arrays[0][:, None]
        return x, x[:, :, 0], lens


if __name__ == '__main__':
    pack(Path(sys.argv[1]))
