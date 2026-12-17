import numpy as np
from cognitive_ultrasound.memory_extra import unpack,validate_code


def test_mask():
    validate_code()
    m=np.stack([np.roll(np.arange(112)%8==0,i) for i in range(5)])
    packed=np.packbits(m,axis=-1)
    f=dict(m112_d112=m,f0_online_auto_m112_d56=packed,
           f0_online_auto_m112_d56_proposed=packed[1:].copy())
    assert np.array_equal(unpack(f,'m112_d56'),m)
    f['f0_online_auto_m112_d56_proposed'][0,0] ^= 1
    with np.testing.assert_raises(ValueError):
        unpack(f,'m112_d56')
