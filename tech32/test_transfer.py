import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import os

import torch

from cognitive_ultrasound.field_model import Engine
from cognitive_ultrasound.field_mechanism import write_json
from meas27.training import run_sequence, partition
from meas28.experiment import audit
from tech30.pack import H, W, GROUPS
from .model import Adapted, initialize, CONFIG, selected, ld, ECHO
from .train import optimizer, train_batch, freeze_acquisition, train_fold
from .run import TASKS, PACK, report


class Toy:
    def __init__(self, p):
        self.root = p
        self.rows = [dict(group=g, width=140, lines=18, key=g, frames=9, source='fixture') for g in GROUPS]
        write_json(p/'index.json', self.rows)
        self.x = {g:torch.rand(9, 1, 32, 140) for g in GROUPS}

    def __truediv__(self, name):
        return self.root/name

    def batch(self, rows, dev):
        x = torch.stack([self.x[r['key']] for r in rows], 1)
        return x, x[:, :, 0], torch.tensor([len(x)]*len(rows))


class TestTransfer(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(91)
        self.src = Engine('fresh_TD')
        self.echo = {k:p.detach() for k,p in self.src.named_parameters()}

    def test_transfer_is_complete(self):
        for a in CONFIG:
            net = Adapted(a, 35)
            initialize(net, self.echo)
            for k, v in self.echo.items():
                self.assertTrue(torch.equal(v, dict(net.named_parameters())[k]))
            self.assertEqual(net.reader.depth.shape[2], 326)
            self.assertEqual(net.policy.cold_mask.shape[-1], 140)
            self.assertEqual(int(net.policy.cold_mask.sum()), 35)
        with self.assertRaises(ValueError):
            initialize(net, dict(list(self.echo.items())[1:]))

    @torch.no_grad()
    def test_original_engine_equivalence(self):
        net = Adapted('A', 18, height=32)
        initialize(net, self.echo)
        echo = Engine('fresh_TD', net.spec)
        echo.load_state_dict(net.state_dict(), strict=True)
        prev = state = p = s = None
        for t in range(4):
            eps, idx, _, rand, _ = net.noise(1, 110+t, False)
            m,_ = net.choose(prev, rand)
            v = echo.policy.cold_mask if t == 0 else echo.policy.choose(p)[0]
            self.assertTrue(torch.equal(v,m))
            obs = selected(torch.rand(1,1,32,W),m)
            y = torch.where(m[:,None], obs[:,0]*2-1, 0.)
            p,s,late,_,_ = echo.receive(y,m,p,s,eps,idx,t>=2)
            prev,state,b,_,_,_ = net.receive(obs,m,prev,state,eps,idx,t>=2)
            torch.testing.assert_close(p.post,prev.post)
            torch.testing.assert_close(s.image,state.image*2-1)
            if t>=2:
                torch.testing.assert_close(late,b*2-1)

    @torch.no_grad()
    def test_masked_only(self):
        for a,k in [('A',18),('B',18),('B',35),('C',35),('D',18)]:
            net = Adapted(a,k,height=32)
            x = torch.rand(5,1,1,32,W)
            p,q,i,m,_ = run_sequence(net,x,750)
            blind = x.masked_fill(~m[:,:,None,None],float('nan'))
            out = run_sequence(net,blind,750)
            for v,u in zip((p,q,i,m),out):
                self.assertTrue(torch.equal(v,u))
            for y in (p,q,i):
                self.assertLess(float(((y-x[:,:,0]).abs()*m[:,:,None]).max()),1e-6)
            x[-1].zero_()
            now,lag,_,choices,_ = run_sequence(net,x,750)
            self.assertTrue(torch.equal(m,choices))
            self.assertTrue(torch.equal(p[:-1],now[:-1]))
            self.assertTrue(torch.equal(q[:-2],lag[:-2]))

    def test_virtual_coverage_and_real_age(self):
        net = Adapted('B',18,height=32)
        w = net.flow.lift
        torch.testing.assert_close(w.sum(1),torch.ones(W))
        self.assertEqual(float(net.flow.coincident.sum()),2.)
        x = torch.rand(2,1,32,W)
        m = torch.zeros(2,W,dtype=torch.bool)
        m[0,:18] = True
        m[1,-18:] = True
        eps,idx,_,r,_ = net.noise(2,1,False)
        b,_,_,_,_,(_,exact) = net.receive(x,m,None,None,eps,idx,False)
        self.assertEqual(b.post.shape[-2:],(56,112))
        self.assertEqual(int(exact.sum()),2)
        self.assertTrue(torch.equal(b.real_age==0,m))
        self.assertEqual(net.choose(b,r)[1].shape,(2,W))

    def test_reader_only_then_joint(self):
        for a in ['A','B','D','F']:
            net = Adapted(a,35,height=32)
            initialize(net, self.echo)
            opt = optimizer(net)
            x = torch.rand(9,2,1,32,W)
            for freeze in [True,False]:
                freeze_acquisition(net,freeze)
                z, step = train_batch(net,opt,x,x[:,:,0],torch.tensor([6,9]),1,2,0,1,0,False,freeze)
                self.assertEqual(step,2)
                self.assertEqual(float(z[-1]),15)
                self.assertTrue(torch.isfinite(z).all())
                for prefix in ['policy','flow','reader']:
                    changed = any(not torch.equal(p,self.echo[k]) for k,p in net.named_parameters()
                                  if k.startswith(prefix+'.') and k in self.echo)
                    self.assertEqual(changed,prefix=='reader' or not freeze)

    def test_lock_and_replay(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            src = Toy(p)
            def factory(a,k,echo):
                net = Adapted(a,k,height=32)
                initialize(net,echo)
                return net
            with patch('tech32.train.init_model', factory), patch('tech32.train.EPOCHS',2), patch('tech32.train.WARM',1):
                train_fold('D',18,'a',p/'a',src,self.echo,None,torch.device('cpu'),'abc',False)
                rows = audit(p/'a',partition(src.rows,'a')['test'],'tech')
                self.assertEqual(len(rows),2)

    def test_pairs(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,T32_REV='abc'):
            base = Path(d)
            (base/'report').mkdir()
            for t in TASKS:
                (base/t).mkdir()
                values = dict(now_psnr=20,lag_psnr=21,raw_psnr=17,now_ssim=.8,lag_ssim=.83,
                              now_unmeasured_mae=.08,lag_unmeasured_mae=.07)
                write_json(base/t/'ok.json',dict(revision='abc',data=PACK,echo=ECHO,task=t,
                      job='demo',gpu='demo',gpu_partition='demo',frames=777,clips=25,
                      folds=dict.fromkeys(GROUPS),results=dict(active=values),
                      subject=dict(active=[dict(group=g,**values) for g in GROUPS])))
            report(base/'report')
            self.assertTrue((base/'report'/'paired.csv').exists())


if __name__ == '__main__':
    unittest.main()
