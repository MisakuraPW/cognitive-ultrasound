import unittest
import numpy as np
from cognitive_ultrasound import field_exact as f


class Exact(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(47)
        p=np.stack([np.eye(f.W)*.3 for _ in range(f.BANDS)])
        m=rng.normal(size=(f.BANDS,f.W,2))
        u,_=np.linalg.qr(m)
        q=np.full((f.BANDS,2),.12)
        self.params=(p,u,q,np.zeros_like(q)+.75,np.full(f.BANDS,.02))

    def test_exact_posterior_and_ranks(self):
        row,ledger,xyz=f.trial((8,42,811,self.params))
        self.assertLess(row["gap"],1.e-9)
        self.assertAlmostEqual(row["step"],row["cross"]+row["innovation"]+row["predict"])
        self.assertTrue((np.diff(ledger[:,1])<1e-12).all())
        self.assertLessEqual(row["motion_r90"],2)
        self.assertLessEqual(row["known_r90"],2)
        self.assertGreater(row["unknown_r90"],6)
        self.assertGreater(row["acquisition_mse"],0.)
        self.assertEqual(xyz.shape,(42,6))

    def test_first_update_matches_direct_conditioning(self):
        p,U,var,_,noise=self.params
        static,_,_,x=f.generate(self.params,8,77)
        A=f.actions(8,29)
        y,_,_=f.filtering(self.params,static,x,A)
        for j in range(f.BANDS):
            c=p[j]+(U[j]*var[j])@U[j].T
            idx=A[0]
            correct=c[:,idx]@np.linalg.solve(c[np.ix_(idx,idx)]+noise[j]*np.eye(len(idx)),x[0,j,idx])
            np.testing.assert_allclose(y[0,1,j],correct,atol=1e-10)
