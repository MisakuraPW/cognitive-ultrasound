"""Reference integrity and pairing tests with synthetic masks and scores."""
import unittest
from pathlib import Path
import tempfile
import json
import numpy as np

from benchmark import baseline, compare, mask_hash, METRICS, digest


class Reference(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.d = Path(self.t.name)
        frames = np.full(160,64,dtype=int)
        frames[[7,69,94]] = [56,63,56]
        raw = np.zeros((160,64,112),bool)
        for n,m in zip(frames,raw):
            m[:n,:14] = True
        scores = np.tile([25.,.78,.05],(160,1))
        src = self.d/"benchmark.npz"
        np.savez_compressed(src,frames=frames,masks=np.packbits(raw,axis=2),target=scores,fast=scores[:64])
        setup = dict(arm="score",sha256=digest(src),metrics=list(METRICS),study="v1",
                     readout="immediate",gpu="NVIDIA L20",precision="FP32",
                     masks=[mask_hash(a[:n]) for a,n in zip(raw,frames)])
        (self.d/"benchmark.json").write_text(json.dumps(setup),encoding="utf-8")
        self.rows = []
        for i in range(96):
            self.rows.append(dict(case=i,arm="new",frames=frames[i],study="v1",steps=8,
                   gpu=setup['gpu'],readout="immediate",precision="FP32",particles=2,lines=14,cold=500,
                   warm_count=frames[i]-1,backend="other",cold_mask_sha=mask_hash(raw[i,:1]),
                   mask_sha=setup["masks"][i],revision="1"*40,weights_sha="0"*64,config_sha="4"*64,
                   psnr=25.01,ssim=.8,unobserved_mae=.04))

    def check(self):
        return compare(self.rows,"new","replay96",self.d)

    def test_identity_and_gains(self):
        q=self.check()
        self.assertAlmostEqual(q['metrics']['psnr']['delta'],.01)
        self.assertEqual(q['metrics']['unobserved_mae']['wins'],96)
        self.assertEqual(q['warm_frames'],6031)

    def test_policy(self):
        self.rows=self.rows[:64]
        for r in self.rows:
            r.update(backend="casl",steps=16)
        compare(self.rows,"new","policy16",self.d)
        self.rows[-1]['steps']=4
        with self.assertRaises(ValueError):
            compare(self.rows,"new","policy16",self.d)

    def test_changed(self):
        for key,val in [('cold',50),('mask_sha','9'*64),('study','v2'),('config_sha','a'*64),
                ('warm_count',4),('psnr','nan'),('gpu','A6000'),('case',2)]:
            with self.subTest(key=key):
                was=self.rows[-1][key]
                self.rows[-1][key]=val
                with self.assertRaises(ValueError): self.check()
                self.rows[-1][key]=was

    def test_corrupt(self):
        (self.d/"benchmark.npz").write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            baseline(self.d)

if __name__=="__main__":
    unittest.main()
