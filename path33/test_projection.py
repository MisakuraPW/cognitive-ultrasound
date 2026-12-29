import os
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import projection as p


class TestProjection(unittest.TestCase):
    def test_paired(self):
        r=np.random.default_rng(711)
        a,b=np.repeat([-1.,1.],200),np.tile([-1.,1.],200)
        t=np.tile(a[:,None],(1,p.D))
        y0=np.column_stack([a,r.normal(size=(400,13))])
        y1=np.column_stack([b,np.zeros((400,13))])
        def val(y):
            u,s=p.m.mom(np.column_stack([y,t]),np.ones(len(t)))
            m,c,w,explained=p.projection(u,s)
            z=c+(y-m)@w
            self.assertAlmostEqual(np.square(z-t).mean(),1.-explained)
            return explained
        self.assertGreater(val(y0),0.999)
        self.assertAlmostEqual(val(y1),0.)

    def test_end_to_end(self):
        r=np.random.default_rng(36)
        with tempfile.TemporaryDirectory() as name:
            dest=Path(name)
            (dest/'echo').mkdir()
            for key,n in [('train',240),('val',8),('test',14)]:
                np.save(dest/'echo'/(key+'.npy'),r.normal(size=(n*110,1,112)).astype('f'))
                np.save(dest/'echo'/(key+'_n.npy'),np.full(n,110))
            with patch.dict(os.environ,M27_ROOT=name):
                for wide in (False,True):
                    ans=p.run((dest,wide,26,0))
                    rows=p.make([ans],wide)
                    self.assertEqual(len(rows),2*2*len(p.VARIANTS))
                    self.assertTrue(all(np.isfinite(v['mse']) and v['mse']>0 for v in rows))
                    self.assertTrue(all(v['disagree_fixed']==0. for v in rows
                                        if v['policy']=='fixed_risk'))
                    # An opposite sign at every binary choice must reflect the coin loss.
                    ev=p.m.Events.read('test',0,p.m.plan(26,wide))
                    loss=r.random(size=(ev.n,2))
                    act=r.random(size=(ev.n,1))
                    np.testing.assert_allclose(p.selected(act,loss,ev.video)
                        +p.selected(1.-act,loss,ev.video),2*p.selected(act*0+.5,loss,ev.video))
                    del ev  # close the test memory map before Windows cleans up
