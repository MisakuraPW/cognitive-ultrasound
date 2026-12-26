import unittest
import numpy as np
from .audit import verify_record
from .transfer_data import acs
class CheckReceipts(unittest.TestCase):
    def test_acquisition(self):
        m=np.zeros((4,121),'u1')
        m[:,acs(60)]=1
        m[:,:21]=1
        data=dict(width=121,frames=4,lines=31,actual=31/121,coverage=31/121,overlap=1.)
        meta=dict(anchors=10,**data)
        def packed():return dict(mask=np.packbits(m,axis=-1).tobytes().hex())
        np.testing.assert_array_equal(verify_record(data,packed(),meta),m)
        m[:,60]=0
        m[:,90]=1
        with self.assertRaisesRegex(ValueError,'ACS'): verify_record(data,packed(),meta)
        m[0,5]=0
        with self.assertRaisesRegex(ValueError,'line count'): verify_record(data,packed(),meta)
