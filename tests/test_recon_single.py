import numpy as np
import pytest
from cognitive_ultrasound.recon_single import advance,validate


def test_history_and_keys():
    split=lambda key,n:np.arange(n)+key*10+n
    x=np.zeros((112,112,3),np.float32)
    mask=x.copy()
    buf=x.copy()
    key=1
    def sample(b,m,h,k):
        assert k==(key*10+3)*10+2
        np.testing.assert_array_equal(m[0,:,-1],chosen)
        assert m[0,0,-1]==1 and b[0,0,-1]==0
        return h+1
    for i in range(1,5):
        chosen=np.zeros(112,np.float32)
        chosen[0]=chosen[i:i+13]=1
        y=np.broadcast_to(chosen[None,:,None],(112,112,1)).copy()
        y[:,0]=0
        x,buf,mask,key,_=advance(sample,split,x,buf,mask,key,y,chosen,np)
        assert x.min()==i
        if i>1:
            assert buf[0,i-1,1]==1 and mask[0,i-1,0]==1


def test_inputs():
    m=np.arange(112)[None,:]<14
    y=np.zeros((1,112,112,1),np.float32)
    c=dict(mask=m[0],measurement=y[0],resume_buffer=y[0],
           valid=[False,False,True],resume_posterior_samples=np.zeros((2,112,112,3)))
    validate(c,m,y)
    y[0,0,15]=1
    with pytest.raises(ValueError):
        validate(c,m,y)
