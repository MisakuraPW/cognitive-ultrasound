import unittest
import numpy as np

from cognitive_ultrasound.field_exact import W,BANDS,actions,generate,filtering
from cognitive_ultrasound.field_spectrum import compare,spectra,known_gram,angular_stats


class ProjectedChanges(unittest.TestCase):
    def test_exact_ledger_and_rank(self):
        rng=np.random.default_rng(131)
        c=np.broadcast_to(np.eye(W),(BANDS,W,W))
        u=np.linalg.qr(rng.normal(size=(BANDS,W,2)))[0]
        params=(c,u,np.ones((BANDS,2)),np.full((BANDS,2),.9),np.full(BANDS,.05))
        obj,_,_,y=generate(params,43,11)
        act=actions(len(y),2)
        _,ledger,_=filtering(params,obj,y,act)
        g=known_gram(params,act)
        e=spectra(g)
        np.testing.assert_allclose(e.sum(2).mean(1)/W,[ledger[0,0],ledger[1:8,0].sum(),
             ledger[8:32,0].sum(),ledger[32:,0].sum(),ledger[1:,0].sum(),ledger[:,0].sum()])
        self.assertTrue((e[0,:,14:]<1.e-10).all())
        x=rng.standard_normal((43,56,112))
        info,stats=angular_stats(x,u)
        self.assertTrue(all(0<=info[key]<=1 for key in info if "projection" in key))
        z=np.concatenate([g,stats,stats])
        v=np.concatenate([g,stats[::-1],stats])
        ans=compare(np.stack([z,v]),spectra(z)+spectra(v))
        self.assertEqual(len(ans),14)
        for row in ans:
            self.assertGreaterEqual(row["estimated_r90"],row["history_r90"])
            self.assertAlmostEqual(row["general112"],1.)

    def test_different_histories(self):
        g=np.zeros((2,14,1,112,112))
        g[0,:,:,0,0]=1
        g[1,:,:,1,1]=1
        q=compare(g,spectra(g).sum(0))
        for r in q:
            self.assertAlmostEqual(r["history1"],1)
            self.assertAlmostEqual(r["general1"],0)
            self.assertAlmostEqual(r["pooled1"],.5)
