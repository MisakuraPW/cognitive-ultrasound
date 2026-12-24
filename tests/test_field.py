import json
import tempfile
import unittest
from pathlib import Path
import h5py
import numpy as np
import torch

from cognitive_ultrasound.field_data import buckets,host_batch,sha,save,load
from cognitive_ultrasound.field_steps import Runner,Field,sample,flatten,execute,assert_close
from cognitive_ultrasound.field_runtime import Runtime
from cognitive_ultrasound.field_train import choose,input_seed
from cognitive_ultrasound.field_test import Online,score_case
from cognitive_ultrasound.field_model import Engine,pack,unpack,masked,VARIANTS


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(731)
        self.x=torch.rand(5,2,112,112)*2-1

    def test_no_dropped_videos_and_resume(self):
        n=np.random.default_rng(13).integers(4,700,6985).tolist()
        g=buckets(n,811,1)
        self.assertEqual(sorted(sum(g,[])),list(range(len(n))))
        self.assertEqual(g[37:],buckets(n,811,1)[37:])
        self.assertNotEqual(g,buckets(n,811,2))
        self.assertTrue(all(12<=len(v)<=24 for v in g))
        self.assertNotEqual(input_seed(811,1,1,0),input_seed(811,1,1,8))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)
            ns=[4,5]
            for i,a in enumerate(ns):
                with h5py.File(path/str(i),"w") as f:
                    f["data/image"]=(self.x[:a,i].numpy()-1)*30
            x,n,t=host_batch(path,["0","1"],ns,[1,0],3,4,False)
            self.assertEqual(t,9)
            self.assertEqual(n.tolist(),[5,4,0])
            torch.testing.assert_close(x[1:6,0],self.x[:,1])
            self.assertEqual(float(x[5:,1].abs().sum()+x[:,2].abs().sum()),0.)

    def test_causal_and_transport(self):
        x=self.x[0]
        torch.testing.assert_close(unpack(pack(x[:,None])),x[:,None])
        eps=torch.randn(2,4,2,1,56,112)
        idx=torch.arange(4)[None].expand(2,-1)
        net=Engine("carry").eval()
        m=net.policy.cold_mask.expand(2,-1)
        with torch.no_grad():
            a=net.receive(x,m,None,None,eps,idx,False)
            other=net.receive(masked(x,m),m,None,None,eps,idx,False)
            assert_close((*a[0],*a[1]),(*other[0],*other[1]))
            f=a[0]
            b=Field(f.post.flip(1),f.forecast.flip(1),f.last,f.age)
            torch.testing.assert_close(net.policy(f),net.policy(b),rtol=1.e-5,atol=1.e-5)
            self.assertTrue((net.policy.choose(f)[0].sum(1)==14).all())
            alternative=net.flow.source(eps,3-idx,b,m)
            expected=net.flow.source(eps,idx,f,m)
            torch.testing.assert_close(alternative,expected)
            self.assertGreater(float((expected-net.flow.source(eps,idx,b,m)).abs().sum()),0)
            self.assertFalse(expected[:,:,0].masked_select(m[:,None,None,None]).any())

    def test_labels_cannot_enter_online_particles(self):
        m=Engine("detail")
        args=sample(self.x,torch.tensor([3,2]),2,23,True)
        mask=m.policy.cold_mask.expand(2,-1)
        v=masked(self.x[1],mask)
        q=(v,mask,None,None,args.noise[0],args.picks[0],False)
        with torch.no_grad():
            def get(value):
                return m.receive(*q,torch.full((2,2,2,56,112),value),args.tau[0],torch.ones(2))
            a,b=get(0.),get(.6)
            assert_close((*a[0],*a[1]),(*b[0],*b[1]))
            self.assertFalse(torch.equal(a[-1][-1],b[-1][-1]))

    def test_gradient_accumulation_and_restart(self):
        net=Engine("fresh")
        q=sample(self.x,torch.tensor([3,2]),1,123,True,.4)
        opt=torch.optim.AdamW(net.parameters(),lr=.0001)
        raw=Runner(net,True,False)
        out=raw(q,None,None)
        self.assertEqual(int(out[0][-1]),5)
        grads=[p.grad.clone() for p in net.parameters()]
        micro=Runtime({(True,True):raw},1)
        metric,_=micro.step(q,None,True)
        torch.testing.assert_close(metric,out[0],atol=2.e-5,rtol=2.e-5)
        for a,b in zip(grads,net.parameters()):
            torch.testing.assert_close(a,b.grad,atol=2.e-5,rtol=2.e-5)
        opt.step()
        with tempfile.TemporaryDirectory() as td:
            dest=Path(td)/"ck.pt"
            save(dest,dict(weights=net.state_dict(),state=opt.state_dict()))
            self.assertEqual(len(sha(dest)),64)
            result=load(dest)
            other=Engine("fresh")
            other.load_state_dict(result["weights"])
            second=torch.optim.AdamW(other.parameters(),lr=.0001)
            second.load_state_dict(result["state"])
            for z,op in ((net,opt),(other,second)):
                Runner(z,True,False)(q,None,None)
                op.step()
            for a,b in zip(net.parameters(),other.parameters()):
                self.assertTrue(torch.equal(a,b))

    def test_prediction_boundaries_and_final_padding(self):
        net=Engine("carry")
        q=sample(self.x,torch.tensor([3,2]),1,701,False)
        base=execute(net,q,None,None,False,False)[0]
        self.assertEqual(base[:,-2:].tolist(),[[3.,2.],[2.,1.]])
        self.assertEqual(base[1,0].item(),base[1,1].item())
        other=self.x.clone()
        other[3:,1]=100
        out=execute(net,q._replace(x=other),None,None,False,False)[0]
        torch.testing.assert_close(out,base)
        history=[{"epoch":i,"selection":1.0} for i in range(1,9)]
        self.assertFalse(choose(history[:7])[2])
        self.assertTrue(choose(history)[2])

    @torch.no_grad()
    def test_real_sparse_api(self):
        for v in VARIANTS:
            a=Online(Engine(v).eval(),torch.device("cpu"))
            a.reset("a",True)
            ms=[]
            outputs=[]
            late=[]
            for t,x in enumerate(self.x[:,0]):
                ix=a.plan()
                self.assertEqual(ix.unique().numel(),14)
                if not t:
                    self.assertEqual(ix.tolist(),list(range(0,112,8)))
                self.assertRaises(RuntimeError,a.plan)
                self.assertRaises(RuntimeError,a.receive,ix.flip(0),x[:,ix].T)
                y,z=a.receive(ix,x[:,ix].T)
                self.assertTrue(torch.equal(y[:,ix],x[:,ix]))
                self.assertEqual(z is not None,t>=2)
                if z is not None:
                    self.assertTrue(torch.equal(z[:,ms[-1]],self.x[t-1,0][:,ms[-1]]))
                    late.append(z)
                ms.append(ix)
                outputs.append(y)
            self.assertEqual(len(set(i.data_ptr() for i in outputs)),len(outputs))
            m=torch.zeros(5,112,dtype=torch.bool).scatter_(1,torch.stack(ms),True)
            # The API never inspects unchosen pixels. Test both report rows.
            t={k:dict(dt=[[1.,3.]]*5,wall=.1) for k in ("now","late")}
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/"case.json"
                score_case(path,"sig",0,self.x[:,0].numpy(),m.numpy(),torch.stack(outputs).numpy(),
                    torch.stack([outputs[0],*late,outputs[-1]]).numpy(),t)
                rows=json.loads(path.read_text())["rows"]
                self.assertEqual([r["wait_frames"] for r in rows],[0,1])
                self.assertTrue(all(r["lines"]==14 and r["projection"]==0 for r in rows))
