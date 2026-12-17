"""No CUDA, no proprietary or clinical data required."""
from pathlib import Path
import tempfile, unittest
from types import SimpleNamespace
import numpy as np
from frozen_replay import canonical,push,receipt,frame_inputs,frozen_forward,summarize_case
from benchmark import mask_hash


class Model:
    """Deliberately reuses a single output tensor across steps."""
    def __init__(self,kind='ok'):
        self.adapter=self
        self.state=self
        self.kind=kind
        self.seen=[]
        self.buffer=np.zeros((112,112,1),np.float32)
        self.jax=SimpleNamespace(devices=lambda:[SimpleNamespace(device_kind='NVIDIA L20')],
                        config=SimpleNamespace(jax_default_matmul_precision='highest'))

    def restore(self,cold):
        self.seed=cold['seed'].copy()
        cold['prediction'].fill(3.)
        self.seen.clear()

    def step(self,sparse,m,force=True,collect_action=True):
        self.seen.append(sparse.copy())
        self.buffer.fill(-.5+len(self.seen)/100.)
        np.copyto(self.buffer,sparse,where=sparse!=0)
        self.seed+=1
        if self.kind=='mask':
            m[:]=False
        if self.kind=='project':
            self.buffer.fill(.1)
        if self.kind=='measurement':
            sparse.fill(1.)
        if self.kind=='nan':
            self.buffer[0]=np.nan
        return self.buffer,None,None,None


class Locked(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(1000)
        self.x=rng.uniform(-1,1,(4,112,112,1)).astype('float32')
        self.mask=np.zeros((4,112),bool)
        self.mask[:,7:21]=True
        self.keys=np.arange(3)
        self.cold=dict(mask=self.mask[0].copy(),prediction=self.x[0].copy(),
           measurement=frame_inputs(self.x,self.mask,0)[0],seed=np.array(0))

    def replay(self,engine=None):
        return frozen_forward(engine or Model(),self.x,self.mask,self.cold,self.keys)

    def test_no_future_or_hidden_values(self):
        m=Model()
        r=self.replay(m)
        self.assertEqual(len(m.seen),3)
        for t,y in enumerate(m.seen,1):
            self.assertTrue(np.all(y[:,~self.mask[t],:]==0.))
            np.testing.assert_array_equal(y[:,self.mask[t]],self.x[t][:,self.mask[t]])
        for i in range(1,4):
            self.assertAlmostEqual(float(r['images'][i,0,0,0]),-.5+i/100.,6)
        np.testing.assert_array_equal(self.x[0],self.cold['prediction'])
        self.x[1:,:,:7]+=0.13
        r2=self.replay()
        np.testing.assert_array_equal(r2['images'],r['images'])
        self.x[-1,:,10]+=.3
        r3=self.replay()
        np.testing.assert_array_equal(r3['images'][:-1],r['images'][:-1])
        self.assertFalse(np.array_equal(r3['images'][-1],r['images'][-1]))

    def test_wrong_key_or_bad_outputs(self):
        for kind in ('nan','mask','measurement','project'):
            with self.assertRaises(ValueError):
                self.replay(Model(kind))
        self.keys[1]=7
        with self.assertRaises(ValueError):
            self.replay()

    def test_metrics(self):
        data=self.replay()
        z=summarize_case(self.x,self.mask,self.cold,data,data,lambda x,r:np.ones((3,4)))
        self.assertEqual(z['warm_count'],3)
        self.assertEqual(z['mask_sha'],mask_hash(self.mask))
        with self.assertRaises(ValueError):
            summarize_case(self.x,self.mask,self.cold,data,data,lambda x,r:np.ones((4,4)))

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'item.json'
            record=dict(key='hello',row={'n':4})
            push(p,dict(sha=canonical(record),data=record))
            self.assertEqual(receipt(p,'hello')['n'],4)
            with self.assertRaises(ValueError):
                receipt(p,'wrong')
            record['row']['n']=5
            push(p,dict(sha='bad',data=record))
            with self.assertRaises(ValueError):
                receipt(p,'hello')


if __name__=='__main__':
    unittest.main()
