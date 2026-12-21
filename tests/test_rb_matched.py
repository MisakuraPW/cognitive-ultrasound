import unittest
from pathlib import Path
import numpy as np
import torch
from cognitive_ultrasound import rb_matched as r
from cognitive_ultrasound.rb_dual_run import pack,loss_block


class TestMatched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=r.configure(True,2)
        cls.x=torch.rand(20,112,112)*2-1
        cls.x[0,:,0]=0
        cls.nets=r.ColdFlow().eval(),r.StudentFlow("a-large",stable=True).eval(),r.Strategy("score").eval()

    def test_w_and_metrics(self):
        self.assertEqual(r.frozen(Path("absent"),"jumpw",self.d),(None,{}))
        w=r.Dual("w").eval()
        a=r.stream(self.x,"a","jumpw",None,w)
        row=r.metrics(self.x.numpy(),a)
        self.assertEqual(row["frames"],20)
        self.assertEqual(row["projection"],0)
        self.assertEqual(row["never"],0)
        np.testing.assert_array_equal(a[1][[0,-1]],a[2][[0,-1]])
        self.assertEqual(len(r.cohort()[1]["val"]),400)

    def test_matched_training(self):
        x=self.x[:10]
        zero=r.stream(x,"a","jumpw",None)
        jump=r.stream(x,"a","jumpf",self.nets)
        for k in ("mask","y"):self.assertTrue(torch.equal(jump[k],zero[k]))
        self.assertEqual(zero["z"].count_nonzero(),0)
        self.assertTrue((jump["mask"][:8].sum(0)==1).all())
        b=pack([jump,r.stream(x[:7],"b","jumpf",self.nets)],self.d)
        reader=r.Dual("predict")
        loss,s,n=loss_block(reader,b,None,0,8)
        loss.backward()
        loss,_,k=loss_block(reader,b,s,8,10)
        loss.backward()
        self.assertEqual(n+k,17)

    def test_causality(self):
        net=r.Dual("predict").eval()
        x=self.x[:7]
        def run(x,on=True):return r.stream(x,"id","scoref",self.nets,net,on)
        a=run(x)
        off=run(x,False)
        for j in (0,1,3):np.testing.assert_array_equal(a[j],off[j])
        b=run(torch.where(torch.as_tensor(a[0])[:,None],x,-x))
        for j in range(4):np.testing.assert_array_equal(a[j],b[j])
        b=run(torch.cat([x[:4],-x[4:]]))
        for j,l in enumerate([5,4,3,5]):np.testing.assert_array_equal(a[j][:l],b[j][:l])
        self.assertFalse(np.array_equal(a[2][1:-1],a[1][1:-1]))
        for image in a[1:3]:
            np.testing.assert_array_equal(image.transpose(0,2,1)[a[0]],x.numpy().transpose(0,2,1)[a[0]])


if __name__=="__main__":unittest.main()
