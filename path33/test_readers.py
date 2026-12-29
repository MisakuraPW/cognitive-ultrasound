import os,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import readers as r
from . import moments as m


class Matched(unittest.TestCase):
    def test_independent_gram_and_calibration(self):
        rng=np.random.default_rng(220)
        for wide in (False,True):
            z=rng.normal(size=(11000,1,112)).astype("f")
            ev=m.Events(z,[110]*100,0,m.plan(26,wide))
            fold=ev.video%2
            lab=rng.integers(0,r.N,ev.n)
            g=r.grams(ev,lab,fold)
            native=m.train_readers(ev,fold)
            for k in (0,1):
                rich=r.solve(g[k],"rich_global")
                np.testing.assert_allclose(rich[0,0],native["A",k],atol=1.e-10)
                np.testing.assert_allclose(rich[1,1],native["B",k],atol=1.e-10)
                pred=r.score(g[1-k],rich)
                direct=m.contrast(m.packets(ev,native,k))
                np.testing.assert_allclose(pred,[np.average(direct[(fold!=k)&(lab==j)],
                         weights=ev.w[(fold!=k)&(lab==j)]) for j in range(r.N)],atol=1.e-9)
            # All expanded features are functions of the same 36 inputs.
            s=slice(31,166)
            for ab in ("A","B"):
                x=m.packet(ev,s,ab)
                hist=x[:,8:22]
                reads=x[:,22:36]
                np.testing.assert_array_equal(x[:,36:40],np.abs(hist[:,:4]-x[:,4:8]))
                np.testing.assert_array_equal(x[:,40:54],np.abs(reads))
                center=reads[:,1] if wide else reads[:,-1]
                np.testing.assert_array_equal(x[:,54:],center[:,None]*hist[:,:4])

    def test_run(self):
        rng=np.random.default_rng(757)
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)/'echo'
            folder.mkdir()
            for split,n in [('train',240),('val',8),('test',14)]:
                np.save(folder/(split+'.npy'),rng.normal(size=(n*110,1,112)).astype('f'))
                np.save(folder/(split+'_n.npy'),np.full(n,110))
            with patch.dict(os.environ,M27_ROOT=root):
                for wide in (False,True):
                    rows=r.report([r.one((wide,26,0))],wide)
                    self.assertEqual(len(rows),2*len(r.ARMS)**2)
                    for row in rows:
                        self.assertGreater(row["mse"],0)
                        if row['policy']==row['reader']:
                            self.assertAlmostEqual(row['interaction'],0)
                            self.assertEqual(row['disagree'],0)
