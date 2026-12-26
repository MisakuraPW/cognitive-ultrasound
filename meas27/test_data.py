import unittest
import numpy as np
from .transfer_data import raw_features, reduce_axis, acs, normalize_mr, readout, public_files, split_mr

class Data(unittest.TestCase):
    def test_depth(self):
        f=np.random.default_rng(27).normal(size=(3,652,5)).astype('f')
        z=reduce_axis(f,160)
        np.testing.assert_allclose(z.mean(1),f.mean(1),atol=1e-6)
    def test_tx(self):
        a=np.random.default_rng(2).normal(size=(6,680,64,2)).astype('f')
        one=raw_features(a)
        a[3:]*=8
        b=raw_features(a)
        self.assertEqual(b.shape,(6,160,6))
        np.testing.assert_array_equal(one[:,:,:3],b[:,:,:3])
        self.assertTrue(np.any(one[:,:,3:]!=b[:,:,3:]))
    def test_mr(self):
        rng=np.random.default_rng(83)
        z=(rng.normal(size=(3,4,224,112))+1j*rng.normal(size=(3,4,224,112))).astype('complex64')
        p,t,_=normalize_mr(z,56)
        z[1:]*=7; z[0,...,:20]*=11
        q,u,_=normalize_mr(z,56)
        np.testing.assert_array_equal(p[0,...,acs(56)],q[0,...,acs(56)])
        self.assertGreater(abs(u-t).mean(),.01)
        self.assertEqual(readout(z[0].transpose(2,0,1),256,128,96).shape,(112,4,128))
    def test_splits(self):
        files=[r for r in public_files() if r['name'].endswith('.h5')]
        a=split_mr(files)
        self.assertEqual(len(a),165)
        self.assertEqual(a,split_mr(files[::-1]))
        self.assertEqual(set(a.values()),{'train','test','val'})
