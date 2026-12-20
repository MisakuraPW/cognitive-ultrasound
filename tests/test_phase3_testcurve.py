import unittest
import numpy as np
from cognitive_ultrasound import phase3_testcurve as t
from test_phase3_curve import Dummy, fixture


class TestFull(unittest.TestCase):
    def test_split(self):
        n=[28,44,50,51,53]+list(range(80,575))
        parts=t.split(n)
        self.assertEqual(sorted(sum(parts,[])),list(range(500)))
        cost=[sum(n[i]-1 for i in g) for g in parts]
        self.assertLessEqual(max(cost)-min(cost),max(n))
        self.assertEqual(len(set(t.c.ARMS)),11)

    def test_full(self):
        x,cold=fixture()
        x=np.tile(x,(16,1,1,1))
        r=t.c.run_case(Dummy(),x,cold,extra_reads=True)
        row=t.enrich(1,50,50,r,cold,len(x),np.zeros(5))
        self.assertEqual((row["frames"],row["warm"],row["common"]),(96,95,93))
        self.assertAlmostEqual(row["all_psnr"],row["now_psnr"]*95/96)
        self.assertAlmostEqual(row["same_psnr"],row["lag2_psnr"])
        self.assertAlmostEqual(row["warm_total_s"],1+94*.002)
