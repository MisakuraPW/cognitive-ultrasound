import itertools
import unittest
import numpy as np
import torch

from cognitive_ultrasound.field_model import Engine,FieldSpec
from cognitive_ultrasound.field_response import (sample_risks,moment_overlap,histories,outcome,
    distribution,final_stats,split_energy,metrics_ledger,vector_rank)


class Response(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(234)
        self.make=lambda:torch.Generator().manual_seed(613)

    def test_history_moment_checkpoint(self):
        from cognitive_ultrasound.field_response import HistorySpectrum,ANGLE_TERMS
        import tempfile
        from pathlib import Path
        b=HistorySpectrum()
        b.indices=(0,1)
        a=np.broadcast_to(np.eye(112),(7,112,112))
        for case in b.indices:
            for key in ANGLE_TERMS:b.record(case,key,a*(case+1))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"cursor.npz"
            rec=dict(next=1,records=[dict(case=q) for q in b.indices],stamp="toy")
            b.save(path,rec)
            restored=HistorySpectrum()
            self.assertEqual(restored.restore(path),rec)
            r=restored.finish(2)["truth"]
            self.assertEqual(r["estimated_r90"],101)
            self.assertEqual(r["pooled_r90"],101)
            self.assertAlmostEqual(r["general8"],8/112)
            self.assertAlmostEqual(r["mass"],1.5)
            with self.assertRaises(ValueError):restored.finish(3)
            b.save(path,dict(records=[]))
            with self.assertRaises(ValueError):restored.restore(path)

    def test_angular_projection_and_distance_masses(self):
        from cognitive_ultrasound.field_response import radial_profile,location_metrics
        rng=np.random.default_rng(313)
        u=np.linalg.qr(rng.normal(size=(7,112,2)))[0]
        seq=np.repeat(u[None,:,:,0],40,axis=0).repeat(8,axis=1)
        r=radial_profile({"unit":seq},u)
        self.assertAlmostEqual(r["unit_warm_projection"],1.)
        self.assertEqual(r["unit_orth_r90"],0)
        m=torch.zeros((3,112),dtype=torch.bool)
        m[:,:14]=True
        truth=torch.ones((3,56,112))
        zero=truth*0.
        row=location_metrics(m,truth,zero,zero,truth,truth)
        masses=sum(v for k,v in row.items() if k.endswith("_mass"))
        sq=sum(v for k,v in row.items() if k.endswith("_prior"))
        torch.testing.assert_close(masses,torch.full_like(masses,98/112))
        torch.testing.assert_close(sq,masses)

    def test_factor(self):
        y=torch.randn(4,3,7,32)
        m=torch.rand(3,32)>.2
        var=split_energy(y,m)
        ref=y.var(0,unbiased=False).mean(1)
        torch.testing.assert_close(var.sum(1),(ref*m).sum(1)/m.sum(1))
        v=y[0]
        z=torch.stack([v,v,v+1,v+1])
        torch.testing.assert_close(split_energy(z,m),torch.tensor([.25,0.,0.]).expand(3,-1))

    def test_subsets(self):
        z=torch.randn(2,6,7,12)
        v=torch.randn(2,7,12)
        m=torch.full((2,12),True)
        res,*_=sample_risks(z,v,m,(2,4,6))
        for k,r in res.items():
            actual=torch.stack([((z[:,s].mean(1)-v)**2).mean((1,2))
                                for s in itertools.combinations(range(6),k)])
            torch.testing.assert_close(r,actual.mean(0))

    def test_moments(self):
        x=torch.randn(3,32,13,dtype=torch.float64)
        p,h=moment_overlap(x)
        for i,y in enumerate(x):
            a,b=[v.T.cov()/13 for v in y.chunk(2,0)]
            torch.testing.assert_close(p[i],a.trace()*b.trace())
            torch.testing.assert_close(h[i],(a*b).sum())
        self.assertEqual(vector_rank(np.ones((22,11)))[0],1)

    @torch.no_grad()
    def test_coverage_and_temporal_alignment(self):
        # Include both padding and odd width. No duplicated or omitted final frame.
        shape=FieldSpec(20,29,4)
        seq=torch.randn(6,3,20,29).clamp(-1,1)
        n=torch.tensor([6,4,0])
        for mode in ("carry","direct","detail"):
            model=Engine(mode,shape)
            r=histories(model,seq,n,self.make(),True)
            self.assertEqual([v["frames"] for v in r],[6,4])
            for row in r:
                self.assertLess(row["observed_err"],1.e-7)
                self.assertAlmostEqual(row["after"],np.mean(row["series"]["after"][1:]),places=6)
                row.pop("series")
            summary=final_stats("histories",r)
            self.assertGreater(summary["mean"]["common"],0.)
            s=outcome(model,seq,n,self.make(),True)
            for row in s:
                self.assertAlmostEqual(row["same_4"],4.)
                self.assertEqual(row["observed_16"],0.)
                self.assertAlmostEqual(row["late_4"],np.mean(row["series"]["late_4"]),places=5)
                row.pop("series")
            final_stats("count",s)
            if mode=="direct":
                with self.assertRaises(ValueError):
                    distribution(model,seq,n,self.make())
                continue
            law=distribution(model,seq,n,self.make(),True)
            for row in law:
                self.assertGreater(row["mse_4"],row["mse_128"])
                self.assertAlmostEqual(row["next_mse_4"],np.mean(row["series"]["next_mse_4"][1:-1]),places=6)
                row.pop("series")
            result=final_stats("law",law)
            self.assertTrue(np.isfinite(list(result["moment_ratio"].values())).all())
