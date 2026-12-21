import torch
import numpy as np
from cognitive_ultrasound import rb_live as b
from cognitive_ultrasound.recon_bank import acquire


@torch.no_grad()
def test_live_causal():
    torch.set_num_threads(2)
    torch.manual_seed(471)
    net=b.StudentFlow("a-large",stable=True).eval()
    head=b.Strategy("score").eval()
    reader=b.Reader("bfmem").eval()
    x=torch.randn(5,112,112)
    m=torch.arange(112)[None]%8==0
    x[0,1,0]=0
    init=[torch.randn(1,2,112,112),m,x[:1]*m[:,None]]
    a=acquire(net,head,x,init,"demo",False)
    a["label"]=x.numpy()
    y,mask,z,t,p,w=b.stream(net,head,reader,x,init,"demo")
    np.testing.assert_array_equal(mask,a["mask"])
    np.testing.assert_array_equal(z,a["z"])
    np.testing.assert_array_equal(y*mask[:,None],a["y"])
    offline,_=b.infer(reader,b.data_for(a),x.device,0,timing=True)
    np.testing.assert_allclose(y,offline[:,0],rtol=2e-4,atol=2e-4)
    x[-1]+=100
    y2,m2,*_=b.stream(net,head,reader,x,init,"demo")
    np.testing.assert_array_equal(y2[:-1],y[:-1])
    np.testing.assert_array_equal(mask,m2)
    assert b.timing(t,p,w)["serial_s"]<=w
