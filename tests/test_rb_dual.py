import unittest
import numpy as np
import torch
from cognitive_ultrasound.rb_dual_run import Dual,pack,loss_block,tensors,validate,infer,stats


def sample(n):
    mask=np.arange(112)[None]%8==np.arange(n)[:,None]%8
    x=np.random.default_rng(n).uniform(-1,1,(n,112,112)).astype("f")
    x[0,:,0]=0
    return dict(y=x*mask[:,None],mask=mask,z=np.random.default_rng(n).normal(size=(n,4,56,112)).astype("f"),label=x)


class DualTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.device=torch.device("cpu")
        torch.manual_seed(811)

    def test_causal(self):
        net=Dual("predict")
        a=sample(7)
        now,late,p,dt=infer(net,a,self.device)
        result=stats(a,{"prediction":a["label"][0,...,None]},now,late,p,dt)
        self.assertEqual(result["projection"],0)
        for v in (now,late):
            np.testing.assert_array_equal(v.transpose(0,2,1)[a["mask"]],a["label"].transpose(0,2,1)[a["mask"]])
        a["label"][:]=22
        a["y"][~np.broadcast_to(a["mask"][:,None],a["y"].shape)]=44
        for s,t in zip((now,late,p),infer(net,a,self.device)):
            np.testing.assert_array_equal(s,t)
        a["y"][4:]*=-1
        a["z"][4:]+=1
        b,u,q,_=infer(net,a,self.device)
        for j,k,t in [(now,b,4),(late,u,3),(p,q,5)]:
            np.testing.assert_array_equal(j[:t],k[:t])
            self.assertFalse(np.array_equal(j[t],k[t]))

    def test_ablation(self):
        orig=sample(6)
        counts=set()
        for mode in ("w","carry","predict"):
            torch.manual_seed(52)
            net=Dual(mode)
            counts.add(sum(p.numel() for p in net.parameters()))
            cur,late,prior,_=infer(net,orig,self.device)
            a,b,_,_=infer(net,dict(orig,z=orig["z"]*0),self.device)
            if mode=="w":
                np.testing.assert_array_equal(cur,a)
                np.testing.assert_array_equal(late,b)
            else:self.assertFalse(np.array_equal(cur,a))
            with torch.no_grad():net.forecast[-1].bias.add_(.1)
            u,v,q,_=infer(net,orig,self.device)
            self.assertFalse(np.array_equal(prior,q))
            if mode=="carry":
                np.testing.assert_array_equal(u,cur)
                np.testing.assert_array_equal(v,late)
            else:self.assertFalse(np.array_equal(u,cur))
        self.assertEqual(len(counts),1)

    def test_continuity(self):
        net=Dual("predict")
        group=[tensors(sample(n)) for n in (10,6)]
        y,m,z,x,lens=batch=pack(group,self.device)
        s=None
        seen=0
        for l,r in ((0,8),(8,10)):
            net.zero_grad()
            val,s,n=loss_block(net,batch,s,l,r)
            val.backward()
            seen+=int(n)
            self.assertTrue(all(not t.requires_grad for t in s))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
        self.assertEqual(seen,16)
        self.assertEqual(len(validate(net,group,self.device)),2)
        with torch.no_grad():
            ref=None
            for t in range(10):
                ref,_,_,_=net(y[:,t],m[:,t],z[:,t],ref)
            for a,b in zip(ref,s):torch.testing.assert_close(a,b,atol=0,rtol=0)
            a,b=ref.image.clone(),ref.h.clone()
            cur,_,_,extra=net(y[:,0],m[:,0],z[:,0],ref,False)
            image=cur.image.clone()
            net.refine(ref,cur,*extra)
            self.assertTrue(torch.equal(a,ref.image) and torch.equal(b,ref.h) and torch.equal(image,cur.image))
