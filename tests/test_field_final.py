import tempfile
import unittest
from pathlib import Path
import numpy as np
from cognitive_ultrasound.field_final import ARMS, FIELDS, rank, mask_stats, contrasts


class Final(unittest.TestCase):
    def test_budget_and_order(self):
        m=np.zeros((4,112),dtype=bool)
        m[:,::8]=True
        bits=lambda:np.packbits(m,axis=1).tobytes().hex()
        self.assertEqual(mask_stats(bits(),4)["min_gap"],8)
        m[3,1]=True
        with self.assertRaises(ValueError):mask_stats(bits(),4)
        rows=[dict(variant=k,score=x,ms=t,resident_bytes=b,card="a",node="n",runtime="g",fold="v")
              for k,x,t,b in zip(ARMS,[26.,26.015,25.98],[1.,1.01,.2],[2,1,1])]
        self.assertEqual(rank(rows,variants=ARMS)["winner"]["variant"],"B")
        with self.assertRaises(ValueError):rank(rows)

    def test_pairs(self):
        cases={k:{m:[dict.fromkeys(FIELDS,i)]*500 for m in ("now","late")} for i,k in enumerate(ARMS)}
        with tempfile.TemporaryDirectory() as folder:
            result=contrasts(Path(folder),cases)
            self.assertEqual(len(result),36)
            self.assertEqual(result[0]["mean"],1.)
