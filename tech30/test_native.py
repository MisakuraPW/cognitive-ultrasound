import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from meas27.training import train_batch, run_sequence, partition
from meas28.experiment import audit
from meas28.mrbench import cold
from meas27.transfer import finish
from .native import Native
from .pack import H, W, Bank, GROUPS, encode, white, first_lines, pack_one, sha, SOURCE
from .run import RegularTest, report, ARMS, by_subject, paired
from cognitive_ultrasound.field_mechanism import write_json
from unittest.mock import patch
import os


class TestNative(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(811)

    def test_reuse_iq(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            iq = np.random.default_rng(12).normal(size=(9, H, W, 2)).astype('f')
            path = root/'a1.hdf5'
            with h5py.File(path, 'w') as f:
                f[SOURCE] = iq
                f['tracks/track_0/scan/polar_angles'] = np.linspace(-.65, .65, W)
                f.create_dataset('tracks/track_0/data/raw_data', shape=(9, W, 680, 64, 2), dtype='i2')
            (root/'a1').mkdir()
            row = dict(name=path.name, bytes=path.stat().st_size, sha256=sha(path))
            z = iq[..., 0]+1j*iq[..., 1]
            np.savez(root/'a1'/'native.npz', iq=z)
            self.assertEqual(pack_one(row, root, root)['frames'], 9)
            z[3, 0, 21] += 1j
            np.savez(root/'a1'/'native.npz', iq=z)
            with self.assertRaisesRegex(ValueError, 'cached IQ'):
                pack_one(row, root, root)

    def test_gain_and_split(self):
        a = np.random.default_rng(3).normal(size=(3, 32, W, 2)).astype('f')
        b = a.copy()
        b[1:] *= 80.
        b[0][:, ~first_lines()] *= 90.
        self.assertEqual(white(a), white(b))
        x = encode(a, white(a))
        np.testing.assert_array_equal(x[0][:, :, first_lines()], encode(b, white(b))[0][:, :, first_lines()])
        np.testing.assert_allclose(np.hypot(x[:, 1], x[:, 2]), x[:, 0], atol=2.e-7)
        rows = [dict(group=s) for s in GROUPS]
        for f in GROUPS:
            p = partition(rows, f)
            self.assertEqual([len(p[k]) for k in ('train', 'val', 'test')], [4, 1, 1])

    @torch.no_grad()
    def test_blind_full_resolution(self):
        net = Native(18, 'iq', 'set').eval()
        x = torch.rand(4, 1, 3, H, W)
        a, lag, ref, m, _ = run_sequence(net, x, 345)
        self.assertTrue(torch.equal(m[0, 0], cold(W, 18, False)))
        for img in (a, lag, ref):
            self.assertEqual(img.shape, x[:, :, 0].shape)
            self.assertLess(float(((img-x[:, :, 0]).abs()*m[:, :, None]).max()), 1.e-6)
        # Make every unobserved value nonfinite. Selection, both outputs, and interpolation must be invariant.
        blind = x.masked_fill(~m[:, :, None, None], float('nan'))
        p, q, i, mask, _ = run_sequence(net, blind, 345)
        for u, v in ((a, p), (lag, q), (ref, i), (m, mask)):
            torch.testing.assert_close(u, v, rtol=0, atol=0)
        # An entirely different final acquisition cannot affect the earlier instantaneous readout.
        x[-1].zero_()
        p, q, _, mask, _ = run_sequence(net, x, 345)
        torch.testing.assert_close(m, mask)
        torch.testing.assert_close(p[:-1], a[:-1])
        torch.testing.assert_close(q[:-2], lag[:-2])

    def test_losses(self):
        x = torch.rand(9, 2, 3, 32, W)
        for features, plan in [('env', 'score'), ('iq', 'set')]:
            net = Native(35, features, plan, height=32)
            opt = torch.optim.AdamW(net.parameters(), lr=1.e-4)
            init = [w.detach().clone() for w in net.parameters()]
            for ep in (1, 7):
                vals, n = train_batch(net, opt, x, x[:, :, 0], torch.tensor([7, 9]), ep,
                                      48, 0, 1, 0, False, 6)
                self.assertTrue(torch.isfinite(vals).all())
                self.assertEqual(n, 2)
                self.assertEqual(int(vals[-1]), 16)
            changed = {id(w) for w, old in zip(net.parameters(), init) if not torch.equal(w, old)}
            for part in (net.flow, net.e_flow, net.reader, net.e_reader, net.policy, net.interact):
                if part is not None:
                    self.assertTrue(changed.intersection(map(id, part.parameters())))

    def test_complete_replay(self):
        bank = Bank.__new__(Bank)
        device = bank.device = torch.device('cpu')
        bank.x = {'a1': torch.rand(11, 3, 32, W)}
        row = dict(key='a1', group='a', source='demo', frames=11, width=W, lines=35)
        net = Native(35, 'env', 'score', height=32)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            finish(p, net, bank, [row], device)
            rows = audit(p, [row], 'tech')
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(r['now_acquired_max_error'] == 0 for r in rows))
            _, _, _, m, _ = run_sequence(RegularTest(net), bank.x['a1'][:,None], 810000)
            self.assertTrue(torch.equal(m[0, 0], cold(W, 35, False)))
            self.assertTrue((m.sum(-1) == 35).all())
            self.assertTrue(torch.equal(m[1].roll(1, -1), m[2]))

    def test_summary(self):
        rows = [dict(group=g, frames=11, now_wall_s=1., lag_wall_s=1.2, now_psnr=12., lag_psnr=13.,
                     now_ssim=.8, lag_ssim=.9, now_unmeasured_mae=.1, lag_unmeasured_mae=.09)
                for g in GROUPS]
        means, s = by_subject(rows)
        self.assertEqual(means['now_whole_fps'], 11.)
        self.assertEqual(paired(s, s, 'self')[0]['mean_difference'], 0.)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'M27_REV':'test'}):
            p = Path(folder)
            for task in ARMS:
                (p/task).mkdir()
                write_json(p/task/'ok.json', dict(task=task, revision='test', frames=777, groups=6,
                    clips=25, job='X', gpu='A', lines=int(task[:2]), results=dict(active=means),
                    subject=dict(active=s, random=s, regular=s)))
            (p/'report').mkdir()
            report(p/'report')
            self.assertEqual(len((p/'report'/'summary.csv').read_text().splitlines()), 9)


if __name__ == '__main__':
    unittest.main()
