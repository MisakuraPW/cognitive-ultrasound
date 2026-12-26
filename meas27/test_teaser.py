import unittest
import numpy as np
from .teaser import design,choose_pair,interpolate,ANCHOR,POS,TARGET,CFG,err,physical_context
class TeaserTest(unittest.TestCase):
    def setUp(self):
        self.a=np.random.default_rng(7).normal(size=(21,24,len(POS))).astype('f')
    def test_features(self):
        t=np.array([7])
        x,y=design(self.a,t)
        a=self.a.copy()
        a[8:]+=5
        a[:,:, [POS.index(i) for i in TARGET]]-=2
        np.testing.assert_array_equal(design(a,t)[1],y)
        a[7]+=6
        x1,y1=design(a,t)
        np.testing.assert_array_equal(x,x1)
        self.assertFalse(np.allclose(y,y1))
    def test_mask(self):
        for key in ('A','B'):
            z=self.a.copy()
            z[:,:,[i for i,c in enumerate(POS) if c not in CFG['S']+CFG[key]]]+=21
            np.testing.assert_array_equal(interpolate(self.a,key),interpolate(z,key))
        lines=np.broadcast_to(np.array(POS,dtype='d'),(21,24,len(POS)))
        self.assertLess(np.max(err(lines)),1e-20)
    def test_cases(self):
        k=np.arange(1,21)
        a=np.column_stack((k,-k))
        s=np.vstack((a,-a))
        cuts,meta=choose_pair(s,s,np.zeros(40,dtype='i'),np.arange(40))
        i,j=cuts
        self.assertGreaterEqual(j-i,5)
        self.assertTrue((s[i]==-s[j]).all())
        self.assertGreaterEqual(s[i,0],meta['training']['AB']['cut'])

if __name__=='__main__':unittest.main()
