import tempfile
import unittest
from pathlib import Path
import numpy as np
import h5py

from cognitive_ultrasound import field_controls as c


class Response(unittest.TestCase):
    def test_exact_shrinkage(self):
        rng=np.random.default_rng(5)
        pop=c.cov(rng.normal(size=(50,112)))
        individual=c.cov(rng.normal(size=(200,112)))
        k=c.dense(pop)
        u=c.dense(individual)-k
        g,h=c.benefit(k,u,individual)
        for alpha in [0.,.25,1.]:
            expected=c.risk(k,individual)-c.risk(k+u*alpha,individual)
            self.assertAlmostEqual(2*g*alpha-h*alpha**2,expected,11)

    def test_unknown_truth_and_controls(self):
        rng=np.random.default_rng(3)
        values=rng.uniform(-60,0,(37,112,112)).astype("f")
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)
            for part in ["train","val"]:
                (f/part).mkdir()
                with h5py.File(f/part/"a.hdf5","w") as h:
                    h["data/image"]=values
            shared,n=c.population([(f,"a.hdf5")])
            self.assertEqual(n,37)
            base=shared.mean(0)
            r=c.validate_case((f,0,"a.hdf5",base,c.estimators(shared),np.ones((3,8))*.5))
            for k,v in r.items():
                self.assertTrue(np.isfinite(v),k)
            self.assertEqual(r["synthetic_truth_r90"],2)
            self.assertGreater(r["synthetic_update_r90"],2)
            self.assertAlmostEqual(r["total_energy"],r["static_energy"]+r["motion_energy"]+r["cross_energy"],7)
            self.assertAlmostEqual(r["mean_energy"],r["law_energy"]+r["action_variation"],7)
            self.assertAlmostEqual(r["est_mse"],r["est_bias"]+r["est_variance"],6)
            self.assertAlmostEqual(r["shared"],r["common_mean"],6)
            e,m,*_=c.trace(c.image(f,"train","a.hdf5"),c.seed_of("a.hdf5"))
            changed=np.where(m[:,None],e,e+10)
            old=c.root_stats(e,m,len(e),base)[0]
            new=c.root_stats(changed,m,len(e),base)[0]
            np.testing.assert_allclose(old[:2],new[:2])
            self.assertFalse(np.allclose(old[2],new[2]))

    def test_static_limit(self):
        x=np.repeat(np.random.default_rng(7).normal(size=(1,56,112)).astype("f"),42,axis=0)
        a=c.trace(x,784)
        row=c.temporal_summary(x,a,784)
        self.assertEqual(row["real_truth_r90"],0)
        self.assertGreater(row["static_update_r90"],0)
        self.assertEqual(row["motion_energy"],0.)
