import unittest
import torch
from cognitive_ultrasound.field_model import Engine, FieldSpec
from cognitive_ultrasound.field_link import Link, Linked, Readout, Ranker, features, risk_parts, ACTION, READ


class Controls(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(44)
        spec = FieldSpec(28, 16, 3)
        self.net = Engine("fresh", spec).requires_grad_(False)
        self.m = spec.first()
        self.y = torch.randn(1, 28, 16)
        self.noise = (torch.randn(1,4,2,1,14,16),torch.zeros(1,4,dtype=torch.long))
        self.b,self.s,*_ = Linked(self.net).receive(self.y,self.m,None,None,*self.noise,False)

    def test_pairing(self):
        b=self.b
        rev=b._replace(forecast=b.forecast.flip(1))
        both=rev._replace(post=b.post.flip(1))
        for arm in ACTION:
            torch.testing.assert_close(features(b,arm),features(both,arm))
            self.assertEqual(Ranker(self.net.spec,arm).choose(b)[0].sum().item(),3)
        torch.testing.assert_close(features(b,"marginal"),features(rev,"marginal"))
        self.assertFalse(torch.allclose(features(b,"paired"),features(rev,"paired")))
        # Relabel both slots at just one angle. Only the cross-column terms change.
        col=b.forecast.clone()
        col[...,3]=col.flip(1)[...,3]
        post=b.post.clone()
        post[...,3]=post.flip(1)[...,3]
        alt=b._replace(forecast=col, post=post)
        torch.testing.assert_close(features(b,"paired"),features(alt,"paired"))
        self.assertFalse(torch.equal(features(b,"angular"),features(alt,"angular")))

    def test_identity(self):
        a,e,_,v,c=risk_parts(self.b,self.y,self.m)[0]
        torch.testing.assert_close(e-a,v+c)
        ref=self.net.receive(self.y,self.m,self.b.field(),self.s,*self.noise,True)
        for arm in READ:
            head=Readout(self.net.reader,arm)
            result=Linked(self.net,head).receive(self.y,self.m,self.b,self.s,*self.noise,True)
            torch.testing.assert_close(result[0].field(),ref[0])
            if arm=="MS":
                torch.testing.assert_close(result[1:3],ref[1:3])
            hidden=self.y.masked_fill(~self.m[:,None],float("nan"))
            same=Linked(self.net,head).receive(hidden,self.m,self.b,self.s,*self.noise,True)
            torch.testing.assert_close(same[:3],result[:3])

    def test_sham(self):
        h=Readout(self.net.reader,"CS")
        a=h(self.y,self.m,self.b,self.s,True,True)
        b=h(-self.y,self.m,self.b,self.s,True,True)
        torch.testing.assert_close(a[-1],b[-1])
        self.assertFalse(torch.equal(a[1],b[1]))
        (a[-1]+a[1]).mean().backward()
        self.assertIsNone(h.reader.cell.weight.grad)
        self.assertIsNotNone(h.sham[0].weight.grad)
        self.assertIsNotNone(h.reader.smooth[0].weight.grad)

    def test_power(self):
        from cognitive_ultrasound.field_link import signed_power, naive_power
        f=torch.randn(60000,4,1,4)
        self.assertLess(abs(signed_power(f).mean().item()),.015)
        self.assertGreater(naive_power(f).mean().item(),.30)
        common=torch.randn(60000,4,1,1)
        x=(.6**.5)*common+(.4**.5)*f
        self.assertAlmostEqual(signed_power(x).mean().item(),.36,delta=.025)
        torch.testing.assert_close(signed_power(x),signed_power(x[:,[2,0,3,1]]),atol=1.e-5,rtol=2.e-5)

    def test_block(self):
        from cognitive_ultrasound.field_link_fit import readers,closed,compute_rank,observations
        from cognitive_ultrasound.field_steps import sample
        q=sample(torch.randn(10,2,28,16),torch.tensor([8,5]),1,11,False)
        h=[Readout(self.net.reader,a) for a in READ]
        with torch.no_grad():
            (v,r),old,*ss=readers(self.net,h,False,q,None,*[None]*5)
            (ref,),b,s=closed(Linked(self.net),q,None,None)
            torch.testing.assert_close(ref[0],v[2])
            torch.testing.assert_close(v[0,:,4],torch.tensor([6.,3.]))
            torch.testing.assert_close(r[:,1]-r[:,0],r[:,3]+r[:,4])
            torch.testing.assert_close(old,b)
        readers(self.net,h,True,q,old,*ss)
        for head in h:
            self.assertTrue(all(p.grad is not None for p in head.parameters()))
        self.assertTrue(all(p.grad is None for p in self.net.parameters()))
        packed=torch.cat((features(b,"angular"),b.age[:,None]/32),1)
        for arm in ACTION:
            p=Ranker(self.net.spec,arm)
            torch.testing.assert_close(p(b),compute_rank(p,packed))
        data,obs,mem=observations(Linked(self.net),q,None,None)
        torch.testing.assert_close(obs,b)
        torch.testing.assert_close(mem,s)
        self.assertEqual(data[3].tolist(),[6,3])
        self.assertEqual(data[2].shape,(2,4))

    def test_pipeline(self):
        import tempfile,os,json
        from pathlib import Path
        from unittest.mock import patch
        from cognitive_ultrasound import field_link_fit as fit
        x=torch.randn(18,2,28,16)
        ls=torch.tensor([8,11])
        def stream(*args):
            yield 0,x,ls,19
        splits=("train","val")
        cohort=({s:["a","b"] for s in splits},{s:ls.tolist() for s in splits},"fold")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,SLURM_JOB_ID="42"), patch.multiple(
                fit,BATCH=2,configure=lambda _:torch.device("cpu"),stream=stream,
                export=lambda *a:None,decision=lambda _:("fresh",{},"fold"),
                load_model=lambda *a:self.net,cohort=lambda *a:cohort), patch.object(
                torch.cuda,"get_device_name",return_value="cpu"):
            for group in ("rank","centers"):
                p=Path(tmp)/group
                p.mkdir()
                (p/"revision.txt").write_text("fake")
                fit.main(p,p,p,group)
                record=json.loads((p/"complete.json").read_text())
                self.assertEqual(list(record["chosen"]),list(fit.GROUPS[group]))
                fit.main(p,p,p,group)
                self.assertEqual(record,json.loads((p/"complete.json").read_text()))
