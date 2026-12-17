import torch
import numpy as np
from cognitive_ultrasound.calibrate_fm import joint,shift,normal_eq,rollout,assess
from cognitive_ultrasound.calibrate_report import solve_coefficients,summary,compare
from cognitive_ultrasound.belief_equation import gain
from cognitive_ultrasound.predict_core import depth_chart
from cognitive_ultrasound.student_flow import StudentFlow


def test_solver():
    h=torch.randn(3,56,112)
    a,b=torch.randn_like(h),torch.randn_like(h)
    m=torch.rand(3,112)>.5
    x=h+.56*a+1.1*b
    g,c=normal_eq(x,h,a,b,m)
    assert c==int((~m).sum())*56
    np.testing.assert_allclose(solve_coefficients(g)['bounded'],[.56,1.1],atol=1e-6)
    g,_=normal_eq(h-2*a+3*b,h,a,b,m)
    np.testing.assert_allclose(solve_coefficients(g)['bounded'],[0,1.5])
    z=torch.randn(3,4,56,112)
    assert torch.equal(z,shift(z,a,b,1,1))
    u=shift(z,a,b,.6,1.1)
    torch.testing.assert_close(u-u.mean(1,keepdim=True),z-z.mean(1,keepdim=True))


def test_pair():
    torch.set_num_threads(2)
    f=StudentFlow('a-large',stable=True).eval()
    x=torch.randn(4,112,112)
    p=.92*torch.eye(112,dtype=torch.double)+.001
    m=(torch.arange(112)%8==0)[None]
    init=torch.randn(1,2,112,112),m,x[:1]*m[:,None]
    prev=torch.randn(1,56,112)
    a=joint(prev,x[:1],m,p)
    idx=np.flatnonzero(m.numpy()[0])
    np.testing.assert_allclose(a[0].numpy(),(depth_chart(x[:1])-prev)[0][:,idx].numpy()@gain(p.numpy(),idx,True),atol=2e-6)
    out=rollout(f,x,init,'dummy',p,'online',[1.,1.])
    assert torch.equal(out[4][:,0],out[4][:,2])
    for row in assess(out,x,[1.,1.],'online'):
        assert abs(row['d_mse'])<1e-6
    x2=x.clone()
    x2[1,:,~out[4][0,0]]=90
    r=rollout(f,x2,init,'dummy',p,'online',[1.,1.])
    torch.testing.assert_close(out[3],r[3])
    final=rollout(f,x,init,'dummy',p,'alternate',[.7,.7])
    assert torch.equal(out[4][0],final[4][0])
    stats=summary([dict(case=1,**v) for o,s in [(out,'online'),(final,'alternate')] for v in assess(o,x,[1.,1.],s)])
    assert stats['auto']['extra_free']['n']==1
    im=x.numpy()[...,None]
    q=dict(images=im*.9,masks=np.tile(m.numpy(),(4,1)),keys=np.arange(3))
    assert list(compare(im,dict(auto=q,reference=q)))[0]['d_psnr']==0
