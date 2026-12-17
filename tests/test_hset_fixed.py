import torch
from cognitive_ultrasound.hset_fixed import plan_set, covariance, ARMS


def sample():
    torch.manual_seed(407)
    z=torch.randn(2,4,56,112,dtype=torch.float64)
    i=torch.arange(112,dtype=torch.float64)
    p=.91*torch.exp(-.5*(i[None]-i[:,None]).square()/2)
    return z,p


def test_exact_reduction():
    torch.set_num_threads(2)
    z,p=sample()
    mask,order,scores=plan_set(z,p,1.,True)
    assert (mask.sum(1)==14).all()
    r=1-p[0,0]
    for b in range(2):
        e=(z[b]-z[b].mean(0)).flatten(0,1)
        def error(idx):
            if not len(idx):
                return e.square().sum()
            g=torch.linalg.solve(p[idx][:,idx]+r*torch.eye(len(idx),dtype=p.dtype),p[idx])
            return (e-e[:,idx]@g).square().sum()
        for t in range(14):
            prefix=order[b,:t]
            for j in [order[b,t],order[b,-1]]:
                torch.testing.assert_close(error(prefix)-error(torch.cat((prefix,j[None]))),scores[b,t,j])


def test_coupling_and_permutation():
    torch.set_num_threads(2)
    z,p=sample()
    x=z.clone()
    x[:,:,:,::2]=z.flip(1)[:,:,:,::2]
    for weight in ARMS.values():
        c,d=covariance(z,p,weight),covariance(x,p,weight)
        torch.testing.assert_close(c.diagonal(dim1=1,dim2=2),d.diagonal(dim1=1,dim2=2))
        a,order,q=plan_set(z,p,weight,True)
        assert (a.sum(1)==14).all() and q.isfinite().all()
        assert torch.equal(a,plan_set(z[:,[1,3,2,0]],p,weight))
        _,_,v=plan_set(x,p,weight,True)
        if weight==0:
            torch.testing.assert_close(q,v)
        else:
            assert not torch.allclose(q[:,0],v[:,0])
        assert (plan_set(z*0,p,weight).sum(1)==14).all()
