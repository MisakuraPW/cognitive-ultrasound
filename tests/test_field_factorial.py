import importlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import torch
from cognitive_ultrasound.field_model import Engine, FieldSpec, FRESH_MODES
from cognitive_ultrasound.field_steps import sample, execute
from cognitive_ultrasound.field_resolve import Stage


class Factorial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_effects(self):
        import numpy as np
        from cognitive_ultrasound.field_factorial import effects
        from cognitive_ultrasound.field_model import FACTORS
        vals={}
        for arm in FACTORS:
            t,d,p=[1 if a in arm else -1 for a in "TDP"]
            vals[arm]=np.arange(500)+t*2+d*p*3+t*d*p*4
        want={"T":4,"DP":6,"TDP":8}
        for key,v in effects(vals):
            np.testing.assert_array_equal(v,np.full(500,want.get(key,0)))

    def test_all(self):
        torch.manual_seed(811)
        x=torch.randn(10,1,112,112)
        lengths=torch.tensor([8])
        ref=sample(x,lengths,1,811,True,1.,probe=True)
        self.assertEqual(len(FRESH_MODES),8)
        for variant,arm in FRESH_MODES.items():
            net=Engine(variant,FieldSpec())
            net.stage=Stage("gain",Path("."))
            net.stage.net=net
            d=1+int("D" in arm)
            self.assertEqual(net.flow.d,d)
            q=sample(x,lengths,d,811,True,1.,probe=True)
            self.assertTrue(torch.equal(q.exploration,ref.exploration))
            self.assertTrue(torch.equal(q.noise[:,:,:,:,:1],ref.noise))
            saved=[]
            def trace(mod,args,out):
                f=out[0]
                self.assertEqual(f.post.shape[1:],(4,d,56,112))
                if not torch.is_grad_enabled():
                    self.assertEqual(f.post.size(0),5)
                    self.assertFalse(f.post.requires_grad)
                    self.assertFalse(any(v.requires_grad for v in args[2]))
                else:
                    saved.append(f.forecast)
                    if len(saved)==8:
                        g=torch.autograd.grad(f.forecast.square().sum(),saved[0],
                            retain_graph=True,allow_unused=True)[0]
                        self.assertEqual(g is not None and g.abs().max().item()>0,"T" in arm)
            shapes=[]
            net.flow.register_forward_hook(trace)
            net.reader.register_forward_hook(lambda mod,a,o:shapes.append((a[2].shape,o[0].image.shape)))
            v,b,s=execute(net,q,None,None,True,False)
            self.assertEqual(len(saved),8)
            self.assertEqual(shapes,[((1,4,56,112),(1,112,112))]*8+[((5,4,56,112),(5,112,112))])
            self.assertTrue(torch.isfinite(v).all())
            self.assertFalse(b.forecast.requires_grad)
            self.assertEqual(v[-1],8)
            self.assertGreater(net.policy.net[0].weight.grad.abs().max(),0)
            u=net.flow.source(q.noise[0],q.picks[0],b,s.mask)
            torch.testing.assert_close(u[:,:,1],q.noise[0,:,:,1]*.12,rtol=0,atol=0)
            target=torch.zeros(1,2,d,56,112)
            ctx=(None,target[:,0],target,torch.zeros(1))
            for warm in (False,True):
                score=net.flow.losses(b,ctx,s.mask,target,torch.ones(1),warm)[0,2]
                expected=0
                for z in (b.post,b.forecast):
                    denom=16 if warm and "P" in arm else 12
                    expected+=z.abs().mean()-(z[:,:,None]-z[:,None]).abs().sum((1,2)).mean()/(2*denom)
                torch.testing.assert_close(score,expected)

    def test_published_base(self):
        rev="1720a5817c81dd6451413b471acd3dd8252586a8"
        data=subprocess.check_output(["git","archive","--format=zip",rev,"src/cognitive_ultrasound"])
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                z.extractall(tmp)
            src=Path(tmp)/"src"
            (src/"cognitive_ultrasound").rename(src/"published_c")
            sys.path.insert(0,str(src))
            try:
                def run(pkg):
                    steps=importlib.import_module(pkg+".field_steps")
                    torch.manual_seed(811)
                    net=importlib.import_module(pkg+".field_model").Engine("fresh")
                    net.stage=importlib.import_module(pkg+".field_resolve").Stage("gain",Path("."))
                    net.stage.net=net
                    q=steps.sample(torch.rand(10,1,112,112),torch.tensor([8]),1,20,True,1.,probe=True)
                    result=steps.execute(net,q,None,None,True,False)
                    return (*steps.flatten(result),*(p.grad for p in net.parameters()))
                a,b=run("published_c"),run("cognitive_ultrasound")
                for x,y in zip(a,b,strict=True):
                    torch.testing.assert_close(x,y,atol=0,rtol=0)
                print("Base vs 1720a58: exact tensors",len(a))
            finally:
                sys.path.pop(0)
