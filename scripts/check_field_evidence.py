"""Synthetic interface tests only; no school computation or training."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from cognitive_ultrasound.field_evidence import (collect,choose,times,risks,compact,
                                                 summarize,ssim,score,cov_features)
from cognitive_ultrasound.field_model import Engine,masked

torch.set_num_threads(3)
torch.manual_seed(201)
assert list(times(4))==[2,3]
assert len(times(304))==12
x=torch.randn(6,2,112,112).tanh()
m=torch.zeros(2,112,dtype=torch.bool)
m[:,:14]=True
masks,lines=choose(m,torch.ones_like(m,dtype=torch.float),torch.Generator().manual_seed(1))
assert torch.equal(masks[:,0],m) and torch.all(masks.sum(-1)==torch.tensor([14,14,14,13]))
assert torch.all(masks.any(1).sum(1)==16)
np.testing.assert_allclose(ssim(x[0],x[0]).numpy(),1,atol=1.e-6)
try:
    from skimage.metrics import structural_similarity
    v=structural_similarity(x[0,0].numpy(),x[1,0].numpy(),data_range=2,gaussian_weights=True,
                            sigma=1.5,use_sample_covariance=False)
    np.testing.assert_allclose(ssim(x[0],x[1])[0].item(),v,atol=1.e-5)
except ImportError:
    pass
z=torch.randn(2,4,32,5,6)
c=torch.randn(2,4,5,6)
y=torch.randn(2,1,5,6)
r=risks(z,c,y,True)
torch.testing.assert_close(r['conditional']-r['center'],r['offset']+r['interaction'])
assert torch.all(score(z,y)>=0)
# Exhaust all four iid pairs on a discrete law with Cov=0.5.
import itertools
law=torch.tensor([[1.,1.5],[-1.,-1.5],[1.,-.5],[-1.,.5]])
v=law[torch.tensor(list(itertools.product(range(4),repeat=4)))]
u=cov_features(v[:,:,:1],v[:,:,1:])
torch.testing.assert_close(u[:,0].mean(),torch.tensor(.25))
assert u[:,0].min()<0 and u[:,1].mean()>.25
torch.testing.assert_close(u,cov_features(v[:,[1,3,0,2],:1],v[:,[1,3,0,2],1:]))
with torch.inference_mode():
    for mode in ['fresh','detail','direct','through']:
        net=Engine(mode).eval()
        rows,tab,ex=collect(net,x,[4,6],[0,1],77,1)
        assert len(tab['t'])==6 and len(ex['frame'])==4
        if mode=='fresh':
            # Mutate every unmeasured location at the last physical time.
            changed=x.clone()
            hidden=torch.tensor(ex['hidden'][-1])
            changed[-1,1,:,hidden]=.1234
            _,alt,e2=collect(net,changed,[4,6],[0,1],77,1)
            for k in ['lines','marginal_read','marginal_center','rect_geometry','rect_corr','read_change']:
                np.testing.assert_array_equal(tab[k],alt[k])
            assert not np.array_equal(alt['read'],tab['read'])
            report=summarize(rows,tab)
            with tempfile.TemporaryDirectory() as tmp:
                compact(Path(tmp),report,rows,ex)
                assert np.load(Path(tmp)/'portable.npz')['rows'].shape[0]==2
        if mode=='direct':assert not np.any(tab['sampling'])
        print(mode,'OK',tab['replay'].max(),flush=True)
