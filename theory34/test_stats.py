import unittest
import numpy as np
from common import A,U,L,LAGS,indices,cuts,feature,extract
import maps
import controls as ctl


class Evidence(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(729)

    def test_boundaries(self):
        n=np.array([4,31,57,100])
        for k in LAGS:
            for age in (1,4,8):
                i,t,count=indices(n,k,age)
                rows=[(j,int(n[:j].sum())+a) for j,v in enumerate(n) for a in range(v)
                      if a>=age+1 and 0<=a+k<v]
                self.assertEqual(rows,list(zip(i,t)))
                np.testing.assert_array_equal(count,np.bincount(i,minlength=len(n)))

    def test_masks_and_future(self):
        a=self.rng.normal(size=(40,112,112)).astype("f")
        y=feature(a,40)
        x=extract(a)
        np.testing.assert_allclose(x,y[:,A],atol=1e-6)
        t=np.array([15])
        c=cuts(x[:,13],np.arange(2,40))
        def event(z,k):
            return ctl.condition(z,ctl.summaries(z,49)["pool"],t,48,c,[-.1,.1],k= k,age=1,later=k>0)
        for k in LAGS:
            z=x.copy()
            z[:,-2:]=100
            z[16+int(k>0):]=100
            np.testing.assert_equal(event(x,k),event(z,k))
        with self.assertRaises(ValueError):
            ctl.condition(x,x[:,0],t,48,c,[-.1,.1],1,True,0)

    def test_map(self):
        n=np.array([40,45,49])
        x=self.rng.normal(0,.1,size=(n.sum(),3,112)).astype("f")
        c=cuts(x,indices(n,0)[1])
        for k,later in ((-8,False),(4,True)):
            i,t,ct,cell,_=maps.design(x,n,1,c,k,later)
            m=36 if later else 12
            b=self.rng.uniform(size=(112,m,1008)).astype("f")
            p=self.rng.uniform(size=b.shape).astype("f")
            fit=dict(base=b,plus=p,low=np.zeros((112,m),bool))
            r=maps.evaluate(x,n,1,c,k,later,fit)
            self.assertTrue(np.isnan(r["mean"][:,4,:,4]).all())
            self.assertTrue(np.isfinite(r["guards"]).all())
            self.assertTrue(np.isfinite(r["mean"][:,:,0,:][:,maps.OFF!=0]).all())
            vals=[]
            for v in range(len(n)):
                q=cell[i==v,48]
                target=x[t[i==v]+k,2,49]
                a=b[48,q,224+49]
                z=p[48,q,224+49]
                vals.append(np.mean((a-target)**2-(z-target)**2))
            np.testing.assert_allclose(r["mean"][0,48,2,49],np.mean(vals),atol=2e-6)
            self.assertEqual(r["frames"],len(t))
            self.assertEqual(r["signed"][0][0].shape,(2,223))
        z=maps.train(x,n,1,c,1,True)
        self.assertTrue(z["low"].all())
        np.testing.assert_array_equal(z["base"],z["plus"])

    def test_13(self):
        n=np.arange(33,85)
        i,t,count=indices(n,1)
        x=self.rng.normal(0,.1,size=(sum(n),len(A)))
        c=cuts(x[:,13],t)
        z=ctl.summaries(x,49)["pool"]
        key,fast,strong=ctl.condition(x,z,t,48,c,[-.05,.05],1,False,1)
        y=x[t+1,-2]
        fit=ctl.estimate(i,count,key,y,36)
        ev=ctl.held(i,count,key,y,fast,strong,fit)
        for j in [0,3]:
            sl=i==j
            truth=y[sl,None]<=ctl.GRID
            a,b=fit["F0"][key[sl]],fit["F1"][key[sl]]
            expected=np.mean(np.sum((a-truth)**2-(b-truth)**2,axis=1))*.025
            np.testing.assert_allclose(ev["video_scores"][0,j,3],expected,atol=1e-8)
        self.assertEqual(len(list(ctl.designs(49))),510)

    def test_pipeline(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        n=np.array([36,43,48])
        x=self.rng.normal(0,.1,size=(n.sum(),3,112)).astype("f")
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            with patch.object(maps,"protocol",return_value={}),patch.object(maps,"inputs",return_value=(x,n)),patch.object(maps,"tasks",return_value=[(1,False),(1,True)]):
                maps.main(out,None,1)
            with np.load(out/"test_plus1_k+1.npz") as z:
                self.assertEqual(z["later_delta_anchors"].shape,(5,4,5,3))
            z=x[:,1,A]
            c=cuts(z[:,13],indices(n,0)[1])[:4]
            cache=(z,n,{"train":{"main0":{"cuts":c}}})
            with patch.object(ctl,"protocol",return_value={}),patch.object(ctl,"cached",return_value=cache),patch.object(ctl,"designs",return_value=[(1,j,1,48,"pool") for j in [False,True]]):
                ctl.run(out,None,49)
            with np.load(out/"test_k+1_later1_age1_s48_pool.npz") as f:
                self.assertEqual(f["later_delta"].shape,(5,3,6))
