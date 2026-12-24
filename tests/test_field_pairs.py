import unittest

import numpy as np

from cognitive_ultrasound.field_pairs import MEASURES,VARIANTS,assemble,summarise


class CaseComparison(unittest.TestCase):
    def test_alignment(self):
        t=[37,66]
        r=[dict(case=j,mode="now",lines=14,frames=m,projection=0,wait_frames=0,x=.1*j)
           for j,m in enumerate(t)]
        np.testing.assert_array_equal(assemble(r,t,"now",["x"])["x"],[0.,.1])
        for bad in (r[::-1],r+r[:1],[dict(r[0],lines=15),r[1]],
                    [dict(r[0],projection=1),r[1]],[r[0],dict(r[1],x=np.nan)]):
            with self.assertRaises(ValueError):assemble(bad,t,"now",["x"])
        v=[dict(case=j,valid=m,warm=m-1,x=.1*j) for j,m in enumerate(t)]
        self.assertEqual(len(assemble(v,t,"validation",["x"])["x"]),2)
        with self.assertRaises(ValueError):assemble(v,t[::-1],"validation",["x"])

    def test_bootstrap_is_paired_and_does_not_mix_deadlines(self):
        def make(i):
            data=np.array([0.,3.,18.,-210.])+i
            return dict(validation={"ensemble":data},
                        now={k:data for k in MEASURES},
                        late={k:data+(k!="cold_psnr")*3 for k in MEASURES})
        arms={k:make(i) for i,k in enumerate(VARIANTS)}
        rows=summarise(arms,boots=80)
        for r in rows:
            d=(3 if r["mode"]=="change" else VARIANTS.index(r["arm"])-VARIANTS.index(r["base"]))
            self.assertEqual((r["mean"],r["lo"],r["hi"],r["median"]),(d,)*4)
            self.assertEqual(r["positive"],int(d>0)*4)
        with self.assertRaises(ValueError):summarise({k:v for k,v in arms.items() if k!="detail"},boots=30)
