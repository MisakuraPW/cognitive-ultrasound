import unittest
from unittest.mock import patch
import torch
from .cycle import CycleReader, acquire, cg_dc, high_band, measured, quality_loss, replay
from .cycle_credit import arms_for, credit_step, evaluate_trace, local_value
from .physics import Budget, adj, encode, reveal
from .run import Model, PROTOCOLS, norm, rollout
from .run_cycle import assess, clock_effect, diagnostics, epoch_plan, train_one


class Cine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(717)
        raw = torch.randn(5,1,3,13,41,dtype=torch.complex64)
        self.b = Budget(41,4,'total')
        self.c,self.y,self.gt = norm(raw,self.b)
        self.g = torch.ones(1,4)
        self.n = Model('wide',width=8,steps=1).eval()
        self.r = CycleReader(8,2,2)

    def get(self, rounds, y=None, probe=None, override=None):
        return acquire(self.n,self.y if y is None else y,self.g,self.b,234,rounds,probe,override)

    def test_exact_phase_control(self):
        x,z,m,_ = rollout(self.n,self.y,self.g,self.c,self.b,234,True)
        tape = self.get(0)
        _,_,old = replay(self.n,self.y,tape.mask,self.c,234)
        self.assertTrue(torch.equal(m,tape.mask))
        self.assertTrue(torch.equal(x,old[0]))
        self.assertTrue(torch.equal(z,old[1]))

    def test_budget_cold_and_bands(self):
        y = torch.randn(3,1,2,13,144,dtype=torch.complex64)
        for protocol,r in PROTOCOLS:
            b = Budget(144,r,protocol)
            a = acquire(self.n,y,self.g,b,234,0).mask
            for rounds in (1,2):
                tape = acquire(self.n,y,self.g,b,234,rounds)
                self.assertTrue(torch.equal(tape.mask[0],a[0]))
                used = b.center(1,y.device).expand_as(a).clone()
                for v in tape.peripheral:
                    self.assertFalse((v&used).any())
                    used |= v
                self.assertTrue(torch.equal(used,tape.mask))
                self.assertTrue((used.sum(-1)==b.k).all())
        self.assertEqual(high_band(144,'cpu').sum(),73)
        self.assertEqual(Budget(144,8,'total').acs,12)
        self.assertEqual(Budget(144,8,'total').k,18)
        self.assertEqual(Budget(144,8,'outer').k,29)

    def test_unseen_and_clock(self):
        for r in (0,1,2):
            a = self.get(r)
            corrupt = measured(self.y,a.mask) + 100*(~a.mask)[:,:,None,None]
            self.assertTrue(torch.equal(a.mask,self.get(r,corrupt).mask))
            x = evaluate_trace(self.n,self.r,self.y,a.mask,self.c,234)[1]
            z = evaluate_trace(self.n,self.r,corrupt,a.mask,self.c,234)[1]
            self.assertTrue(torch.equal(x,z))
        a = self.get(2)
        central = measured(self.y,self.c.expand_as(a.mask))
        z = self.get(2,central)
        self.assertTrue(torch.equal(a.peripheral[0],z.peripheral[0]))
        z = self.get(2,measured(self.y,self.c|a.peripheral[0]))
        self.assertTrue(torch.equal(a.mask,z.mask))

    def test_credit_causal_intervention(self):
        probe = (0,2)
        a = self.get(2,probe=probe)
        arms = arms_for(a.probe,7)
        for alt in arms.unbind(1)[1:]:
            z = self.get(2,probe=probe,override=alt)
            rows = [0,1,3,4]
            self.assertTrue(torch.equal(a.peripheral[0][rows],z.peripheral[0][rows]))
            self.assertEqual((a.peripheral[0][2]^z.peripheral[0][2]).sum(),2)
        with self.assertRaises(ValueError):
            self.get(2,probe=probe,override=self.c)
        with self.assertRaises(ValueError):
            self.get(2,probe=(0,0))
        result = local_value(self.n,self.r,self.y,self.gt,a.mask,self.c,234,2)
        self.assertTrue(torch.isfinite(torch.tensor(result)).all())

    def test_credit_only_policy(self):
        for source in ('now','cycle'):
            self.n.zero_grad(set_to_none=True)
            loss,cost = credit_step(self.n,self.r,self.y,self.gt,self.g,self.b,234,2,source,(1,2))
            self.assertTrue(torch.isfinite(cost).all())
            loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in self.n.policy.parameters()))
            for model in (self.n.reader,self.n.fm,self.r):
                self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_cycle_backward_dc_and_temporal_use(self):
        m = self.get(2).mask
        _,im,k = evaluate_trace(self.n,self.r,self.y,m,self.c,234)
        self.assertTrue(torch.equal(measured(k,m),measured(self.y,m)))
        loss = quality_loss(im,self.gt).mean()
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in self.r.parameters()))
        self.assertTrue(all(p.grad is None for p in self.n.parameters()))
        changed = self.y.clone()
        changed[3] *= 2
        _,after,_ = evaluate_trace(self.n,self.r,changed,m,self.c,234)
        self.assertGreater((after[0]-im[0]).abs().max(),1e-6)
        _,plain,_ = evaluate_trace(self.n,self.r,self.y,m,self.c,234,legacy=False,conditions=False)
        self.assertTrue(plain.isfinite().all())

    def test_cg_single_coil_closed_form(self):
        s = torch.ones_like(self.y[0,:,:1])
        prior = torch.randn_like(s[:,0])
        obs = reveal(self.y[0,:,:1],self.c)
        lam = .35
        fitted = cg_dc(prior,adj(obs,s),s,self.c,lam,3)
        expected = (obs+lam*encode(prior,s))/(self.c[:,None,None,:]+lam)
        torch.testing.assert_close(encode(fitted,s),expected,rtol=1e-5,atol=1e-5)

    def test_rotation_and_training_coverage(self):
        d = diagnostics(self.get(2),2)
        self.assertEqual(d['high_counts_by_order'][0],d['high_counts_by_phase'][2])
        row = dict(width=144,key='a')
        plans = [epoch_plan([row],'cycle',ep)[0] for ep in range(1,19)]
        self.assertEqual(len({(b.protocol,b.r,s) for _,b,s in plans}),18)
        for ep in range(1,7):
            for kind in ('seg','phase'):
                self.assertEqual(epoch_plan([row],kind+'-now',ep),epoch_plan([row],kind+'-full',ep))

    def test_clock_effect_distinguishes_order_from_phase(self):
        logs = []
        for start in (0,2,4,6):
            for s in (0,2):
                counts = [99]+[((j+start)%8 if s==0 else j) for j in range(1,8)]
                logs.append(dict(protocol='total',R=8,rounds=s,group='a',key='b',
                                 first_phase=start,high_counts_by_order=counts))
        effects = clock_effect(logs)
        self.assertAlmostEqual(effects['total8_s0'],0.)
        self.assertAlmostEqual(effects['total8_s2'],7.)

    def test_full_training_and_evaluation_contract(self):
        # In-memory synthetic inputs only. No school data and no writes.
        row = dict(key='slice',width=41,group='file',averages=2,scanner='test',view='sax')
        for task,rounds in [('cycle',1),('plain',2),('phase-now',0),('seg-full',2)]:
            loss,_ = train_one(self.n,self.r,task,1,row,self.y,self.g,self.b,rounds)
            loss.backward()
            self.assertTrue(loss.isfinite())
        with patch('mri31.run_cycle.batches',return_value=[([row],self.y,self.g)]), \
                patch('mri31.run_cycle.PROTOCOLS',[('total',4)]):
            cache = {}
            def call(**kw):
                return assess(self.n,self.r,'cycle',None,[row],'cpu',**kw)
            val,_ = call(mask_cache=cache)
            self.assertEqual(len(cache),3)
            self.assertEqual(val,call(mask_cache=cache)[0])
            summary,logs = call(testing=True)
            self.assertEqual(val,summary)
            self.assertEqual([r['rounds'] for r in logs],[0,1,2])
            self.assertTrue(all(r['readouts']==110 and r['dc']==0 for r in logs))
            with self.assertRaises(ValueError):
                call(testing=True,mask_cache=cache)
