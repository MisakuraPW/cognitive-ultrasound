import tempfile, unittest
from pathlib import Path
import numpy as np
import torch
from .report import aggregate,paired,PROBES,MODES
from .probe import probe,summarize,MODELS
from .run import Budget,norm,rollout,Model

class Analysis(unittest.TestCase):
    def test_aggregate(self):
        all_results={}
        self.assertEqual(paired({'u':{'k':3}},{'u':{'k':4}},'k')['low'],-1)
        for m in MODES:
            metrics={k:3.0 for k in PROBES}
            item=dict(instant=metrics,lag1=metrics,timing={},timing_lag={},actual_R=4,acs=4,lines=12,
                      outer_R=6,free_overlap=.22,scanner='x',view='sax',group='a',R=4,protocol='total')
            for kind in ('shared','own'):all_results[kind,m]=[item]
        with tempfile.TemporaryDirectory() as tmp:
            ns,nd=aggregate(all_results,Path(tmp))
            self.assertEqual((ns,nd),(108,160))

    def test_intervention(self):
        torch.manual_seed(12)
        torch.set_num_threads(2)
        x=torch.randn(6,1,3,16,29,dtype=torch.complex64)
        b=Budget(29,4,'total')
        ctr,y,truth=norm(x,b)
        g=torch.ones(1,4)
        results=[]
        for arm in MODELS:
            net=Model(arm,width=8,steps=1).eval()
            mask=rollout(net,y,g,ctr,b,398,False)[2]
            rec=probe(net,y,g,ctr,b,398,truth,mask,dict(group='file',key='key',scanner='scanner',R=4))
            self.assertTrue(all(row['clean_repeat_gap']==0 and np.isfinite(row['delta_clean']) for row in rec))
            if arm=='past':self.assertTrue(all(row['first_changed']==0 for row in rec))
            results.extend(rec)
        with tempfile.TemporaryDirectory() as tmp:
            summarize(results,Path(tmp))
            self.assertTrue((Path(tmp)/'condition_macro.csv').is_file())
