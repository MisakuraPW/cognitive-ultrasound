import unittest
import numpy as np
from .graphics.transfer_tables import group_stats,decision_stats,compare,combine

class TestGroupEvidence(unittest.TestCase):
    def test_nested_means(self):
        rows=[dict(group=g,frames=t,x=v) for g,t,v in [('f',9,1),('a',22,3),('a',90,5)]]
        groups,avg=group_stats(rows,['x'])
        self.assertEqual(groups[0]['frames'],112)
        self.assertEqual(avg['x'],2.5)
        delta=compare([4,1],[2,2])
        self.assertEqual(delta['delta'],.5)
        self.assertEqual(delta['better'],1)
        self.assertEqual(compare([2,3],[4,4],False)['better'],2)
    def test_anchors(self):
        rows=[dict(group='fs01',frames=9,lines=30,width=120,coverage=65/120,overlap=10/30)]
        _,d=decision_stats(rows,True)
        self.assertAlmostEqual(d['free_coverage'],.5)
        self.assertAlmostEqual(d['free_overlap'],0.)
        with self.assertRaises(ValueError):
            decision_stats([{**rows[0],'overlap':0}],True)
    def test_warm_spatial_counts(self):
        from .graphics.positions import counts
        m=np.zeros((9,16),dtype=bool)
        m[:,7:9]=True
        m[0,[2,3]]=True
        m[1:,[0,15]]=True
        a=counts(m,2)
        self.assertEqual(a['end_pair_rate'],1.)
        self.assertEqual(a['end_share'],1.)
        self.assertEqual(a['central_share'],0.)
        self.assertEqual(a['gap'],6.)
        self.assertEqual(a['longest_repeat'],8)
        self.assertAlmostEqual(a['span8'],2/14)
        self.assertTrue(m[:,7:9].all())
        m[1:]=False
        m[1:,[6,7,8,9]]=True
        self.assertEqual(counts(m,2)['central_share'],1.)
        m[7,7]=False
        with self.assertRaises(AssertionError):
            counts(m,2)
    def test_elapsed(self):
        a=dict(cold_ms=6,warm_ms=3,select_mask_ms=1,wall_s=.1,frames=5)
        d=combine([a,dict(a,frames=9,wall_s=.6)])
        self.assertAlmostEqual(d['wall_fps'],20.)
        self.assertEqual(d['cold'],6.)
        with self.assertRaises(ValueError):
            compare([np.nan,9],[10,11])

if __name__=='__main__':unittest.main()
