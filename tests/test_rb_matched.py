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

    def test_last_uses_only_revealed_values(self):
        x=torch.cat([self.x,self.x,self.x[:3]])
        x[:,:,:56]*=.05  # known low-gradient half drives a non-uniform sweep
        self.assertEqual(r.frozen(Path("absent"),"lastw",self.d),(None,{}))
        a=r.stream(x,"a","lastw",None)
        b=r.stream(x,"a","lastf",self.nets)
        hidden=torch.where(a["mask"][:,None],x,-x)
        c=r.stream(hidden,"b","lastw",None)
        for k in ("mask","y"):
            self.assertTrue(torch.equal(a[k],b[k]))
            self.assertTrue(torch.equal(a[k],c[k]))
        self.assertTrue(a["mask"][8:40].reshape(2,16,112).any(1).all())
        self.assertTrue(torch.equal(a["mask"][:8],torch.arange(112)%8==(3*torch.arange(8)[:,None])%8))
        self.assertFalse(torch.equal(a["mask"][8:16],a["mask"][:8]))
        future=r.stream(torch.cat([x[:7],-x[7:]]),"b","lastw",None)
        self.assertTrue(torch.equal(a["mask"][:8],future["mask"][:8]))

    def test_matched_online_reference(self):
        from cognitive_ultrasound.rb_cover_run import Feedback,rollout
        from cognitive_ultrasound.rb_age import scan
        from cognitive_ultrasound.rb_online import Reader
        flow,net,head=self.nets
        reader=Reader("bfmem").eval()
        correction=Feedback("plain").eval()
        c=dict(coefficients=(torch.randn(35,4,2)*.1).tolist())
        x=torch.cat([self.x,self.x[:6]])
        for arm in ("localf","spreadf"):
            mods=self.nets if arm=="localf" else (*self.nets,c)
            a=r.stream(x,"same",arm,mods)
            if arm=="localf":
                ref=scan((net,head,reader),flow,correction,"same",x,"local",.5)
            else:
                ref=rollout((net,head,reader),flow,correction,c,"same",x,"spread")
            np.testing.assert_array_equal(ref[2],a["mask"].numpy())
            b=r.stream(torch.where(a["mask"][:,None],x,-x),"same",arm,mods)
            for k in ("mask","z","y"):self.assertTrue(torch.equal(a[k],b[k]))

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
