import itertools
import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from cognitive_ultrasound import field_mechanism as m


class Probe(unittest.TestCase):
    def test_exact_risk(self):
        x = np.random.default_rng(3).normal(size=(12, 7))
        c = m.cov(x)
        k = np.random.default_rng(42).normal(size=(7, 7))
        masks = np.zeros((21, 7))
        for a, b in zip(masks, itertools.combinations(range(7), 2)):
            a[list(b)] = 1
        actual = np.array([((x-(x*s)@k.T)[:, s == 0]**2).mean() for s in masks]).mean()
        self.assertAlmostEqual(actual, m.risk(k, c, 2), places=11)

    def test_application(self):
        groups, cfg, digest = m.lock()
        self.assertEqual([len(groups[k]) for k in m.NAMES], [6985, 500, 500])
        self.assertEqual(sum(v["frames"] for v in cfg.values()), 1395183)
        self.assertEqual(len(digest), 64)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for group in m.NAMES:
                (root/group).mkdir()
                with h5py.File(root/group/"a.hdf5","w") as f:
                    values=np.random.default_rng(8).uniform(-60,0,(14,112,112)).astype("f")
                    if group=="test":
                        values.fill(np.nan)
                    f["data/image"]=values
            self.assertEqual(m.inspect_one((root,"test","a.hdf5")), (14,None))
            _,train=m.inspect_one((root,"train","a.hdf5"))
            v=m.inspect_one((root,"val","a.hdf5"))
            np.testing.assert_allclose(train, v[1][0])
            m.study(root,train,[v])
            self.assertEqual(json.loads((root/"mechanism.json").read_text())["mean"]["frames"],14)

    def test_prefix_does_not_see_future(self):
        video=np.random.default_rng(42).normal(size=(21,4,112)).astype("f")
        _,obs,c,_=m.data_moments(video,47)
        video[11:] *= -20
        _,other,tail,_=m.data_moments(video,47)
        np.testing.assert_array_equal(obs,other)
        self.assertGreater(np.trace(tail),np.trace(c))

    def test_stationary_solution(self):
        z=np.random.default_rng(6).normal(size=(400,112)).cumsum(1)
        c=m.cov(z)
        k=m.dense(c)
        _,b=m.quadratic(c)
        self.assertLess(m.risk(k,c),m.risk(m.local(c,4)[0],c))
        self.assertLess(abs(((k@b-m.quadratic(c)[0])*(1-np.eye(112)))).max(),1e-3)
        np.testing.assert_array_equal(k.diagonal(),np.zeros(112))
