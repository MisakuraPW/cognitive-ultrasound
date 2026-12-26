import unittest
import numpy as np
from .acoustics import geometry,receiver,baseband

class TestAcoustics(unittest.TestCase):
    def test_no_other_tx(self):
        gen=np.random.default_rng(1)
        for tue,n,c,d,w,fs,fc in [(True,80,80,2304,1,15625000.,3906250.),
                                  (False,140,64,680,2,6e6,2.5e6)]:
            angles=np.linspace(-.78,.78,n,dtype='f')
            x=np.linspace(-.01,.01,c,dtype='f')
            td=np.zeros((n,c),'f')
            if tue:
                td[:]=np.linspace(0,9.e-6,c)
            geom=geometry(x,angles,fs,fc,1540.,np.zeros(n,'f'),td,d,tue)
            indices=[0,n//2,n-1]
            g=tuple(a[indices] for a in geom[:4])+geom[4:]
            z=gen.normal(size=(3,d,c,w)).astype('f')*100
            a=receiver(z,g,tue)
            z[1:]*=-.1
            b=receiver(z,g,tue)
            np.testing.assert_array_equal(a[:,:,0],b[:,:,0])
            self.assertTrue(np.isfinite(a).all() and a.shape==(10,160,3))
            self.assertGreater(np.abs(a-b).max(),.1)

    def test_demod(self):
        x=np.cos(np.pi/2*np.arange(256))[None,:,None]
        z=baseband(x.astype('f'))
        np.testing.assert_allclose(z[0,12:-12,0],1,atol=.01)

    def test_receive_delays(self):
        # A delay phase known to be aligned by the positive convention.
        x=np.linspace(-.009,.009,64,dtype='f')
        g=geometry(x,[.41],6e6,2.5e6,1540.,[0],np.zeros((1,64)),680,False)
        signal=np.broadcast_to(g[2][:,450:451].conj(),(1,680,64))*100
        b=receiver(np.stack((signal.real,signal.imag),-1),g,False)
        self.assertGreater(b[7,110,0],.97)
        self.assertLess(b[8,110,0],.3)
