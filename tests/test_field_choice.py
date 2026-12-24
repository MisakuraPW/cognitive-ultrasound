import unittest
import numpy as np
from cognitive_ultrasound.field_choice import rank,sequence,aggregate,assess,VARIANTS


class LockedReadout(unittest.TestCase):
    def test_rotate(self):
        for key in VARIANTS:
            for pos in range(len(VARIANTS)):
                self.assertEqual(sum(sequence(i)[pos]==key for i in range(500)),100)

    def test_rank(self):
        rows=[dict(variant=k,score=s,ms=t,resident_bytes=z,card="X",node="Y",
                   runtime="cuda-graph",fold="A")
              for k,s,t,z in zip(VARIANTS,[27,27.01,27.013,26.9,27.022],
                                  [1.0,1.2,1.19,.8,1.5],[30,26,29,22,26])]
        self.assertEqual(rank(rows)["winner"]["variant"],"carry")
        rows[0]["card"]="other"
        with self.assertRaises(ValueError):rank(rows)
        with self.assertRaises(ValueError):rank(rows[1:])

    def test_aggregate(self):
        cases=[]
        for n,ms in ((6,1.),(10,1.5)):
            clip=np.zeros((n,20,12))
            mask=np.zeros((n,12),bool)
            mask[:,:3]=True
            y=clip.copy()
            y[:,:,3:]=.1
            times={k:dict(wall=n*ms/1000,dt=np.full((n,2),ms)) for k in ("now","late")}
            cases.append({"a":assess(clip,mask,y,y,times)})
        v=aggregate(cases,"a")
        self.assertAlmostEqual(v["ms"],(4+12)/12)
        self.assertAlmostEqual(v["late_cold"],1.25)
        self.assertAlmostEqual(v["now_mae"],.075)
        self.assertAlmostEqual(v["late_unobserved_mae"],.1)
        self.assertAlmostEqual(v["now_fps"],16/.021)
        self.assertEqual(v["frames"],16)
        y[0,0,0]=1.
        with self.assertRaises(ValueError):assess(clip,mask,y,y,times)
