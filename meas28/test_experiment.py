import tempfile
import torch
import numpy as np
import unittest
from pathlib import Path
from .experiment import prepare,tue_split,audit
from .actions import Experiment
from meas27.transfer import finish
from meas27.training import batch_data

class TestProtocol(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
    def test_tue(self):
        rows=[dict(key=str(i),group=str(i)) for i in range(12)]
        all_test=[]
        for i in range(6):
            data=tue_split(rows,i)
            self.assertEqual([len(v) for v in data.values()],[8,2,2])
            self.assertEqual(len({q['key'] for v in data.values() for q in v}),12)
            all_test+=data['test']
        self.assertEqual(len({q['key'] for q in all_test}),12)
    def test_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            rows=[dict(key=c,group=c) for c in 'abcdef']
            # Only c,d,e,f tensors exist. Calibration cannot access a or b.
            for c in 'cdef':
                x=np.zeros((2,10,4,5),dtype='f')
                x[:,2]=1
                np.save(root/(c+'_obs.npy'),x)
                np.save(root/(c+'_target.npy'),np.zeros((2,4,5),dtype='f'))
            z=prepare('tech','focusset',root,rows,'a')
            self.assertEqual(z['details']['channels'],[0,3,1,5,6,8])

    def test_receipt(self):
        for domain,mode,w,k,channels in [('tue','richset',80,10,10),('mri','score',110,28,3),
                                         ('tech','set',140,18,6)]:
            mr=domain=='mri'
            net=Experiment(domain,mode,'ref04' if mr else None)
            n,h=10,net.height
            with tempfile.TemporaryDirectory() as d:
                root=Path(d)
                row=dict(key='a1',group='a',source='test',width=w,height=h,lines=k,frames=n,
                         anchors=10 if mr else 0,coils=channels)
                if domain=='tue':row['channels']=[0,2,1,4,6,7]
                v=np.random.default_rng(13).random((n,channels,h,w),dtype=np.float32)
                np.save(root/'a1_obs.npy',v if not mr else v.astype(np.complex64))
                np.save(root/'a1_target.npy',v[:,0])
                x,y,l=batch_data(root,[row],'cpu')
                self.assertEqual(x.shape[2],3 if mr else 6)
                stats=finish(root,net,root,[row],'cpu')
                rec=audit(root,[row],domain)
                self.assertEqual(len(rec),2)
                self.assertEqual('lag_psnr' in stats['active'],not mr)
