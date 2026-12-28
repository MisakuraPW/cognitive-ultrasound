import unittest
from pathlib import Path
import tempfile
import numpy as np
from .common import Fan, display, finish, complete
from .native import beam, ordered_r, compare
from .official import grid_axes, spec
from .paired import regrid, relative, shifts, support
from meas28.acoustics import receiver, geometry, reduce_axis, rf_z


class Tests(unittest.TestCase):
    def test_geometry(self):
        a = np.linspace(-.6,.6,7)
        r = np.linspace(0,.1,31)
        f = Fan(a,r,201,101)
        y = f(np.broadcast_to(r[:,None],f.shape))
        self.assertAlmostEqual(y[50,100],.05,6)
        self.assertEqual(y[1,90],0)
        self.assertGreater(f(np.broadcast_to(a,f.shape))[50,110],0)
        xyz = np.stack([r[:,None]*np.sin(a),y[:31,:7]*0,r[:,None]*np.cos(a)],-1)
        np.testing.assert_allclose(ordered_r(xyz,a,r)[0],r)
        ru,au,err=grid_axes(xyz)
        np.testing.assert_allclose(ru,r)
        np.testing.assert_allclose(au,a)
        self.assertLess(err,1e-9)
        with self.assertRaises(ValueError):
            grid_axes(xyz+0.005)
        with self.assertRaises(ValueError):
            Fan(a[::-1],r)

    def test_config(self):
        cfg,_,track=spec('zea-fund')
        ab,_,other=spec('zea-ray')
        self.assertEqual(track,other)
        self.assertTrue(ab['parameters'].pop('enable_scanline'))
        self.assertEqual(cfg['parameters'],ab['parameters'])
        a,b=(q['pipeline']['operations'] for q in (cfg,ab))
        self.assertEqual(a[:5],b[:5])
        self.assertEqual(a[6:],b[6:])
        self.assertTrue(a[5]['params']['enable_pfield'])
        self.assertTrue(b[5]['params']['enable_aligned_apodization'])
        self.assertEqual(spec('zea-harm')[0]['parameters']['pixels_per_wavelength'],4)
        self.assertNotIn('demodulate',str(spec('zea-tech')[0]))

    def test_full_signal_matches_old_receiver(self):
        rng=np.random.default_rng(811)
        for tue in [False,True]:
            n=2304 if tue else 680
            c=8
            a=np.linspace(-.5,.5,3)
            geom=geometry((np.arange(c)-3.5)*.0003,a,16e6,4e6,1540,
                          np.zeros(3),np.zeros((3,c)),n,tue)
            x=rng.normal(size=(3,n,c,1 if tue else 2)).astype('f')
            z=beam(x,geom,tue)
            old=receiver(x,geom,tue)
            for k in range(2):
                np.testing.assert_allclose(reduce_axis(rf_z(np.abs(z[k])),160),
                                          old[2+k],atol=1e-5)

    def test_paired(self):
        z=np.linspace(.001,.105,400)
        a=np.linspace(-.55,.55,18)
        short=support([z,np.linspace(0,.09,202)])
        self.assertTrue(short[0]>=z[0] and short[-1]<=.09)
        sample=2*z[:,None]+a
        np.testing.assert_allclose(regrid(sample[None],z,a,short,a)[0],
                                   2*short[:,None]+a,atol=1.e-7)
        with self.assertRaises(ValueError):
            regrid(sample[None],z,a,z-.001,a)
        x=np.random.default_rng(9).random((4,len(z),len(a)))
        m=relative(x,x*4)
        self.assertAlmostEqual(m['gain'],.25)
        self.assertAlmostEqual(m['r'],1.)
        self.assertLess(m['calibrated_rel'],1.e-6)
        for region in shifts(x,np.roll(x,-3,axis=1),z):
            for part in region:
                self.assertAlmostEqual(part['lag_mm'],-3*(z[1]-z[0])*1000)

    def test_levels_alignment_and_receipt(self):
        np.testing.assert_allclose(display(np.array([0,.001,.01,.1,1.]),1),
                                   [0,0,1/3,2/3,1],atol=1.e-6)
        x=np.random.default_rng(0).uniform(size=(5,90,6))
        self.assertEqual(compare(x,np.roll(x,6,axis=1))['offset_rows'],6)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'movie').write_bytes(b'abc')
            finish(p,{})
            self.assertTrue(complete(p))
            (p/'movie').write_bytes(b'ab')
            self.assertFalse(complete(p))
