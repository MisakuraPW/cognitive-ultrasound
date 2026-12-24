import itertools
import unittest
import numpy as np
from cognitive_ultrasound.field_historylaw import history,propagated,components,grams,patient


def masks(w,b):
    return np.array([np.diag(np.isin(np.arange(w),idx).astype(float))
                     for idx in itertools.combinations(range(w),b)])


class HistoryTests(unittest.TestCase):
    def test_terms_up_to_four_distinct_coordinates(self):
        rng=np.random.default_rng(8324)
        for w in (3,6,7):
            a=rng.normal(size=(2,w,w))
            c=a@a.transpose(0,2,1)
            k=rng.normal(size=(w,w)) # asymmetric and nonzero diagonal
            for b in range(1,w):
                m=masks(w,b)
                l=m+(np.eye(w)-m)@k@m
                j,t=propagated(c,b,k)
                np.testing.assert_allclose(j,l.mean(0),atol=1.e-12)
                np.testing.assert_allclose(t,np.mean([v@c@v.T for v in l],0),atol=1.e-12)

    def test_all_histories_by_enumeration(self):
        rng=np.random.default_rng(931)
        w=4;b=2;h=2
        k=rng.normal(size=(w,w))
        x=rng.normal(size=(h,4,w))
        first=rng.normal(size=(h,w))
        m=masks(w,b)
        past=[first]
        mu,prefix=history(x,first,b)
        for i in range(4):
            a=mu[:,i,:,None]*mu[:,i,None,:]
            v=prefix(i+1)-prefix(i)
            err=np.stack(past)
            np.testing.assert_allclose(err.mean(0),mu[:,i],atol=1.e-12)
            cov=grams(err.transpose(1,0,2))-a
            np.testing.assert_allclose(v,cov,atol=1.e-12)
            parts,performance=components(a,v,b,k)
            updates=np.array([err@(z+(np.eye(w)-z)@k@z).T for z in m])
            expected=updates.mean(0)
            np.testing.assert_allclose(parts[-1,-1],
                grams(updates.transpose(2,0,1,3).reshape(h,-1,w)),atol=1.e-12)
            np.testing.assert_allclose(parts[-1,1],grams((expected-expected.mean(0)).transpose(1,0,2)),atol=1.e-12)
            np.testing.assert_allclose(np.mean((err-updates)**2)*w/(w-b),performance[1],atol=1.e-12)
            if i+1<4:
                past=[x[:,i+1]+y@(np.eye(w)-z) for y in past for z in m]

    def test_constant_movie(self):
        a,m,r=patient(np.ones((33,56,112),np.float32),np.zeros((112,112)),12)
        self.assertEqual(a.shape,(4,3,4,7,112,112))
        for v in a,m,r:np.testing.assert_array_equal(v,0.)
