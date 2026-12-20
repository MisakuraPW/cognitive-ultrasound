import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from cognitive_ultrasound.curve_join import c,intervals,validate,figure


class TestMerge(unittest.TestCase):
    def test_disjoint_and_paired(self):
        lengths=[40,86,100,181]
        rows=[]
        for k,g in c.ARMS:
            for i,n in enumerate(lengths):
                row=dict(case=i,steps=k,dps=g,frames=n,warm=n-1,common=n-3,lines=14,ms=k+g*.3)
                for read in (*c.READS,"all","lag2"):
                    for met in c.KEYS:row[read+"_"+met]=i+.01*k
                rows.append(row)
        validate(rows,lengths)
        for bad in [rows[:-1],rows+[rows[0]],rows[:-1]+[dict(rows[-1],warm=63)]]:
            with self.assertRaises(ValueError):validate(bad,lengths)
        ci=intervals(rows)
        q=next(r for r in ci if r["steps"]==4 and r["reference"]=="50/50" and r["metric"]=="all_psnr")
        self.assertAlmostEqual(q["lower"],-.46)
        with TemporaryDirectory() as folder:
            figure(Path(folder),ci)
            for ext in ("pdf","svg","png"):
                self.assertTrue((Path(folder)/("curve."+ext)).stat().st_size>2000)
