import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np

from cognitive_ultrasound import phase3_curve as c
from cognitive_ultrasound.preparation.common import read_json
from cognitive_ultrasound.student_protocol import commit_array


def lines(i):
    return np.roll(np.arange(112) < 14, i)


def fixture():
    x = np.random.default_rng(2).uniform(-1,1,(6,112,112,1)).astype("f")
    return x, dict(mask=lines(0), next_mask=lines(1),
                   resume_posterior_samples=np.zeros((2,112,112,3), "f"),
                   seconds=.9)


class Dummy:
    def __init__(self, *args):
        self.adapter = SimpleNamespace(restore=self.restore)
        self.jax = SimpleNamespace(__version__="mock", devices=lambda: [SimpleNamespace(platform="gpu",device_kind="mock")],
                                   config=SimpleNamespace(jax_default_matmul_precision="highest"))
        self.received = []

    def restore(self, cold):
        self.i=0

    def current(self):
        return lines(self.i+1)

    def step(self, measured, current, collect_action):
        self.i+=1
        self.received.append(measured.copy())
        np.testing.assert_array_equal(current,lines(self.i))
        self.adapter.state = SimpleNamespace(seed=np.array([self.i,0]),
            posterior_samples=np.zeros((2,112,112,3),"f"))
        return measured, lines(self.i+1), .001, 1. if self.i==1 else .002


class TestNativeCurve(unittest.TestCase):
    def test_no_leak_and_timing(self):
        x,cold=fixture()
        model=Dummy()
        r=c.run_case(model,x,cold)
        for i,y in enumerate(model.received,1):
            np.testing.assert_array_equal(y,x[i]*lines(i)[None,:,None])
        row=c.row_for(0,50,50,r,cold,len(x))
        self.assertEqual((row["ms"],row["first_ms"],row["warm"],row["common"]),(2.,1000.,5,3))
        self.assertAlmostEqual(row["same_psnr"],row["triple_psnr"],6)
        r["masks"][2]=False
        with self.assertRaises(ValueError):
            c.row_for(0,50,50,r,cold,len(x))

    def test_delayed_slots_use_target_observations(self):
        x,_=fixture()
        m=np.stack([lines(i) for i in range(len(x))])
        w=np.zeros((len(x),112,112,3),"f")
        w[1:,:,:,1]=x[:-1,:,:,0]
        w[2:,:,:,0]=x[:-2,:,:,0]
        q=c.measure_reads(w,x,m)
        self.assertEqual(q[2,4],0.0)
        self.assertAlmostEqual(q[3,4]/q[1,4],1/16,6)
        self.assertAlmostEqual(q[4,4]/q[1,4],1/9,6)

    def test_grid(self):
        self.assertEqual(len(set(c.ARMS)),len(c.ARMS))
        for k,g in c.ARMS:
            idx=c.guidance_indices(k,g)
            self.assertEqual(len(set(idx)),g)
            self.assertEqual(idx[-1],k-1)
            self.assertTrue((idx>=0).all())

    def test_official_path(self):
        with patch.object(c,"Adapter") as adapted, patch.object(c.Official,"__init__",return_value=None) as init:
            c.CurveEngine(Path("fake"),50,50)
            init.assert_called_once()
            adapted.assert_not_called()
            for k,g in c.ARMS[1:]:
                c.CurveEngine(Path("fake"),k,g)
                v=adapted.call_args.args[1]
                self.assertEqual((v["guidance_steps"],v["inference_steps"],v["initial_step"]),(g,k,450))

    def test_two_case_resume_and_digest(self):
        x,a=fixture()
        with TemporaryDirectory() as t, patch.object(c,"N",2),patch.object(c,"WARM",10), \
             patch.object(c,"ARMS",((50,50),(8,4))),patch.object(c,"CurveEngine",Dummy), \
             patch.object(c,"prepare",return_value=(None,dict(names=["a","b"]),"sig")), \
             patch.object(c,"read",return_value=(x,a,"src")):
            p=Path(t)
            for f in ("protocol.json","revision.txt"):
                (p/f).write_text("{}")
            c.main(p,None,None)
            self.assertEqual(read_json(p/"complete.json")["rows"],4)
            with patch.object(c,"run_case",side_effect=AssertionError):
                c.main(p,None,None)
            file=p/"cases/000/s8_g4.npz"
            commit_array(file,dict(bad=np.ones(1)),source="bad")
            with self.assertRaises(ValueError):
                c.main(p,None,None)
