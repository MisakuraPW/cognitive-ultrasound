import tempfile
import unittest
from pathlib import Path

import numpy as np

from cognitive_ultrasound import theory5 as e
from cognitive_ultrasound.localprobe_data import design, groups


class TestJoint(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(821)
        self.n=np.array([4,8,7,11])
        self.x=self.rng.normal(size=(self.n.sum(),len(e.COLUMNS))).astype("f")
        self.fields={(0,col,0):self.x[:,j] for j,col in enumerate(e.COLUMNS)}

    def test_compatibility(self):
        for p in e.designs("reference"):
            vid,w,z,y=e.align(self.n,self.fields,p)
            np.testing.assert_allclose(np.bincount(vid,w),1)
            if p.name.startswith(("main","guard")):
                mode,i=p.name[:-1],int(p.name[-1])
                expected=np.concatenate([design(a,i,mode) for a in np.split(self.x,self.n.cumsum()[:-1])])
                np.testing.assert_array_equal(z,expected)
                c=e.thresholds(z,y)
                h,j=groups(expected,np.array(c["history"]+c["obs"]))
                np.testing.assert_array_equal(e.codes(z,y,c)[0],3*h+j)
            fields=self.fields.copy()
            for col in p.hidden():
                fields[0,col,0]=self.rng.normal(size=self.n.sum())
            np.testing.assert_array_equal(e.align(self.n,fields,p)[2],z)
            if p.lag:
                np.testing.assert_allclose(y[:,1],np.concatenate([a[3:] for a in np.split(
                    self.fields[0,p.b,0],self.n.cumsum()[:-1])]))
        self.assertEqual(len(e.designs("regions")),39)

    def test_hidden_guard(self):
        for p in (e.Probe("bad",48,49,70,radius=1),e.Probe("base",48,49,5,background=13)):
            with self.assertRaises(AssertionError):
                p.spec()

    def test_interaction(self):
        v=np.array([1.,-2.,1.])
        t=np.outer(v,v)
        p=np.full((3,3,3),1/9)
        p[0]+=.02*t
        p[1]-=.02*t
        c=e.contrasts(p.reshape(3,9))
        np.testing.assert_allclose(c["tv_A"],0,atol=1.e-12)
        np.testing.assert_allclose(c["tv_B"],0,atol=1.e-12)
        np.testing.assert_allclose(c["ordinal_cov_change"],0,atol=1.e-12)
        self.assertGreater(c["tv_beyond"][0],.1)
        s=e.score_lookup(e.forecasts({"weighted":1000*p.reshape(3,9)}))
        np.testing.assert_allclose(s["odds_joint"],s["odds_linear"]+s["odds_beyond"],atol=1.e-12)
        for k in ("read_A_for_B","updated_odds","odds_beyond"):
            self.assertGreater((p.reshape(3,9)*s[k]).sum(),0)
        q=np.full((3,3,3,3),1/27)
        q[0]+=.002*t[:,:,None]*v
        q[1]-=.002*t[:,:,None]*v
        c=e.contrasts(q.reshape(3,27))
        self.assertGreater(c["tv_three_way"][0],.01)
        np.testing.assert_allclose(c["tv_interaction"],0,atol=1.e-12)

    def test_fixed_odds(self):
        p=e.normalize(self.rng.random((4,9))).reshape(4,3,3)
        q=e.normalize(self.rng.random((4,9))).reshape(4,3,3)
        r=e.unchanged_odds(p,q)
        for j in (1,2):
            np.testing.assert_allclose(q.sum(j),r.sum(j),atol=1.e-8)
        def odds(t):
            return t[:,:2,:2]*t[:,2:,2:]/t[:,:2,2:]/t[:,2:,:2]
        np.testing.assert_allclose(odds(r),odds(p))

    def test_all_splits(self):
        for p in (e.Probe("triple",48,49,70,extra=45), e.Probe("add",48,49,70,background=12)):
            with tempfile.TemporaryDirectory() as path:
                folder=Path(path)
                for split in ("train","val","test"):
                    fields={k:v+self.rng.normal(size=len(v)) for k,v in self.fields.items()}
                    s=e.analyze(p,self.n,fields,split,folder)
                    self.assertEqual(s["eligible"],self.n.sum()-8)
                    self.assertEqual(s["selected_cells"],[])
                    if split=="train":
                        sig=e.digest(folder/"frozen.npz")
                    else:
                        self.assertEqual(sig,e.digest(folder/"frozen.npz"))
                        self.assertEqual(s["all"]["videos"],4)
                        self.assertEqual(s["stable"]["videos"],0)
                    with np.load(folder/(split+".npz")) as z:
                        for k in z.files:
                            self.assertTrue(np.isfinite(z[k]).all(),k)
                        np.testing.assert_allclose(z["per_video_mass"].sum(1),1)
                        self.assertTrue((z["sample_frame"]>=2).all())

    def test_configuration_and_pair_outputs(self):
        import json
        for arm in ("reference","regions"):
            probes=e.designs(arm)
            if arm=="reference":
                fields=self.fields
            else:
                fields={k:self.rng.normal(size=self.n.sum()) for k in e.region_index(probes)}
            with tempfile.TemporaryDirectory() as path:
                root=Path(path)
                for probe in probes:
                    folder=root/probe.name
                    folder.mkdir()
                    for split in ("train","val"):
                        json.dumps(e.analyze(probe,self.n,fields,split,folder),allow_nan=False)
                    with np.load(folder/"val.npz") as z:
                        self.assertTrue((z["sample_frame"]+probe.lag<self.n[z["sample_video"]]).all())
                json.dumps(e.comparisons(arm,root,"val"),allow_nan=False)
