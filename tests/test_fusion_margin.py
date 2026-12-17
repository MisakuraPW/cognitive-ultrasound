import numpy as np
import pytest
from cognitive_ultrasound.fusion_margin import compare,aggregate


def test_prefix_order_vs_set():
    b=np.tile(-np.arange(112,dtype='f'),(3,1))
    w=np.zeros((3,112,112),dtype='f')
    w[1,0,2]=2
    w[2,0,14]=14
    order=np.tile(np.arange(14),(3,1))
    order[1,1:3]=[2,1]
    order[2,1:]=[14,*range(1,13)]
    q=compare(b,w,np.zeros_like(w[0]),order)
    item,rows=aggregate(0,q)
    assert item['same_order']==item['order_only']==item['changed_set']==1
    assert item['first_2']==2 and rows[0]['switch']==0 and rows[1]['switch']==2
    assert rows[1]['reversal']==16 and rows[1]['gap']==14
    assert sum(r['violation'] for r in rows)==0
    assert rows[1]['outside']==0 and rows[0]['certified']==3
    order[2,2]=14
    with pytest.raises(ValueError):
        compare(b,w,np.zeros_like(w[0]),order)


def test_row_shift_invariance():
    rng=np.random.default_rng(9)
    b=rng.normal(size=(5,112))
    w=np.broadcast_to(rng.normal(size=(5,112,1)),(5,112,112))
    q=compare(b,w,np.zeros((112,112)),np.argsort(-b,axis=1)[:,:14])
    assert (q['first']==0).all() and (q['overlap']==14).all()
