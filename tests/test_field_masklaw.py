import itertools
import unittest
import numpy as np

from cognitive_ultrasound.field_masklaw import (
    W,LINES,all_moments,restricted_second_moment,correction,compute)
from cognitive_ultrasound.field_spectrum import r90,spectra


class MeasurementSpectrum(unittest.TestCase):
    def test_every_subset(self):
        x=np.random.default_rng(7).normal(size=(5,7))
        c=x.T@x
        for b in range(1,8):
            grams=[]
            for subset in itertools.combinations(range(7),b):
                m=np.zeros(7,dtype=bool)
                m[list(subset)]=1
                grams.append((x*m).T@(x*m))
            np.testing.assert_allclose(np.mean(grams,0),restricted_second_moment(c,b),atol=1.e-11)
        with self.assertRaises(ValueError):restricted_second_moment(c,0)

    def test_single_direction(self):
        rank1=np.ones((W,W))
        s=spectra(restricted_second_moment(rank1,LINES))
        self.assertEqual(r90(s),100)
        self.assertAlmostEqual(s[0]/s.sum(),.125)
        self.assertEqual(r90(spectra(rank1)),1)

    def test_profile(self):
        rng=np.random.default_rng(5)
        v=rng.normal(size=(35,56,W)).astype('f')
        k=np.eye(W,k=1)*.6
        a=all_moments(v,77,k)
        b=all_moments(v,34,k)
        axes=np.linalg.qr(rng.normal(size=(7,W,2)))[0]
        aa=all_moments(v,77,k,axes)
        bb=all_moments(v,34,k,axes)
        np.testing.assert_array_equal(aa[:,:5],a)
        np.testing.assert_array_equal(bb[:,:5],b)
        rows,scale=compute((aa/2,bb/2),axes)
        self.assertEqual(len(rows),40)
        for row in rows:
            self.assertLessEqual(row["pooled"],row["r90"])
            self.assertAlmostEqual(row["same112"],1.)
            self.assertAlmostEqual(row["general112"],1.)
        mask=rng.random(size=v.shape)<.25
        np.testing.assert_array_equal(correction(v,mask,k)[mask],v[mask])
        self.assertAlmostEqual(scale[-1]["factor"],13/111)
