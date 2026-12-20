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

    def test_tradeoff(self):
        from cognitive_ultrasound.curve_frontier import pareto,summarize,figure
        import numpy as np
        np.testing.assert_array_equal(pareto(np.array([1.,1.,3.,4.]),np.array([2.,1.,2.,3.])),[1,0,0,1])
        rows=[dict(case=i,steps=k,dps=g,ms=k+.6*g+i/100,all_psnr=20+np.log(k)+i/10,
                   all_ssim=.7+g*.001+i/1000,all_unobserved_mae=.1-g*.0001+i/2000)
              for k,g in c.ARMS for i in range(6)]
        data=summarize(rows)
        assert len(data)==33
        with TemporaryDirectory() as d:
            figure(Path(d),data)
            assert (Path(d)/"pareto.svg").stat().st_size>2000
