"""Synthetic end-to-end regression checks. No GPUs or ultrasound files needed."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import os
import json
import csv
import tempfile
import numpy as np
from . import lens


class Tests(TestCase):
    def test_straight(self):
        rng=np.random.default_rng(9)
        x=rng.normal(size=(37,1,4,2))
        r=x+np.linspace(0,1,33)[None,:,None,None]*rng.normal(size=(37,1,1,2))
        g=lens.geometry(r)
        np.testing.assert_allclose(g['form'],0,atol=1.e-12)
        np.testing.assert_allclose(g['move'],g['drift'])
        np.testing.assert_allclose(g['excess'],0,atol=1.e-12)
        z=lens.geometry(np.repeat(x,33,axis=1))
        np.testing.assert_allclose(z['excess'],0)

    def test_mapping(self):
        rng=np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)/'lens';folder.mkdir()
            src=folder.parent/'echo'
            stats={'sentinel':{'events':5*10*40}}
            for s in ('val','test'):
                f=src/s;f.mkdir(parents=True)
                for j in range(50):
                    ids=np.tile(np.arange(10)+10*j,40)
                    o=dict(case=ids,t=np.repeat(np.arange(40)+1,10),loss_dual=rng.random((400,2,2)))
                    for k in set(lens.RULES)|set(lens.INTERVENTIONS):
                        o['gap_'+k]=rng.standard_normal((400,2))
                    np.savez(f/f'part{j:03d}.npz',**o)
                    if s=='val' and j in lens.TRACE:
                        np.savez(f/f'trace{j:03d}.npz',case=ids,t=o['t'],gap_E2=o['gap_E2'],
                                 trace=rng.normal(size=(400,33,4,2)))
                stats[s]=dict(events=20000)
            (src/'ok.json').write_text(json.dumps(dict(job=2128746,task='echo',revision=lens.PARENT,result=stats)))
            with patch.dict(os.environ,P33_FOLDER=str(folder),P33_REV='test',SLURM_JOB_ID='1'):
                lens.main()
            for fname,n in [('curve',132),('agreement',25),('quartiles',208),('profile',33)]:
                with open(folder/(fname+'.csv'),encoding='utf8') as g:
                    a=list(csv.DictReader(g))
                assert len(a)==n and not {'case','id','t','columns','loss_dual'}&set(a[0])
                if fname=='agreement': assert all(row['H32']=='1' for row in a)
                if fname=='quartiles':assert all(float(r['opportunity'])==0 for r in a if r['arm']=='H32')
                if fname=='profile':assert abs(float(a[0]['center_d2']))<1.e-10
