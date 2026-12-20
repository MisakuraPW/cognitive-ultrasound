import unittest
import numpy as np
from cognitive_ultrasound.phase3_readout import slots,summarize_windows
from cognitive_ultrasound.speedbench import CoarseProfile

class Readout(unittest.TestCase):
    def test_slots(self):
        w=np.arange(18).reshape(6,1,1,3).repeat(2,axis=2)
        y=np.zeros((6,1,2,1))
        y[:,0,1,0]=np.arange(6)+20
        for d,p in enumerate(slots(w,y)):
            np.testing.assert_array_equal(p[:,0,0,0],3*np.arange(6-d)+2+2*d)
            np.testing.assert_array_equal(p[:,0,1,0],y[:6-d,0,1,0])

    def test_scope(self):
        w=np.random.default_rng(42).normal(size=(7,112,112,3)).astype("f")
        x=w[...,2:]*.9
        m=np.zeros((7,112),bool)
        m[:,::8]=True
        y=x*m[:,None,:,None]
        rows=summarize_windows(w,y,x,m)
        self.assertEqual([r["targets"] for r in rows],[6,4,5,4,4,4,5,4,4,4])
        for r in rows[-4:]:
            self.assertAlmostEqual(r["mse"],r["component_mse"]-r["disagreement"],6)

    def test_interval(self):
        from cognitive_ultrasound.student_casl import replay_engine
        from unittest.mock import patch
        with patch("cognitive_ultrasound.student_casl.Adapter") as adapter:
            replay_engine("dummy",8)
            self.assertEqual(adapter.call_args.args[1],dict(initial_step=450,precision="float32",inference_steps=8,guidance_steps=8))
