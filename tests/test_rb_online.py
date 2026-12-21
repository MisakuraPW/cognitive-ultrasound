import unittest
import numpy as np
import torch
from cognitive_ultrasound.rb_online import SparseOnline,ColdFlow,StudentFlow,Reader,Strategy,Lag
from cognitive_ultrasound.rb_online_check import offline,stream,audit,score,verify_prior,raw
from cognitive_ultrasound.rb_start import serial,measures


class TestOnline(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(811)
        self.d=torch.device("cpu")
        self.models=[m.eval() for m in (ColdFlow(),StudentFlow("a-large",stable=True),
                                      Strategy("score"),Reader("bfmem"),Lag(1))]
        torch.nn.init.normal_(self.models[-1].body[-1].weight,0,.02)
        self.api=SparseOnline(self.models,self.d,False)
        self.x=torch.rand(11,112,112)*2-1
        self.x[0,:,0]=0.

    def test_cold_grid_and_old(self):
        ref=offline(self.models,"one",self.x)
        y,m,_=serial(self.models[1:4],self.models[0].draw,"flow","grid","one",self.x.numpy(),None,self.d)
        np.testing.assert_array_equal(ref[0],m)
        np.testing.assert_array_equal(ref[1],y)
        q=score(self.x.numpy(),y,m)
        verify_prior(dict(mask=raw(m[0]),**measures(self.x.numpy(),y,m)),q,m)
        v,s,dt,_=stream(self.api,"one",self.x,True,True)
        self.assertEqual(max(audit(ref,v,s).values()),0)
        for host in (True,False):
            a,_,_,_=stream(self.api,"one",self.x,False,host=host)
            self.assertTrue(torch.equal(a[0],v[0]) and torch.equal(a[1],v[1]))
        self.assertTrue(torch.equal(v[2][[0,-1]],v[1][[0,-1]]))
        self.assertGreater((v[2]-v[1]).abs().max(),0)
        for f in v[1:]:
            self.assertTrue(torch.equal(f*v[0][:,None],self.x*v[0][:,None]))

    def test_ownership_and_sparse_contract(self):
        a=self.api
        with self.assertRaises(RuntimeError):a.plan()
        a.reset("user",True)
        ix=a.plan()
        self.assertTrue(torch.equal(ix,torch.arange(0,112,8)))
        with self.assertRaises(RuntimeError):a.plan()
        for wrong in [ix+1,ix.flip(0),ix[:13]]:
            with self.assertRaises(ValueError):a.receive(wrong,torch.zeros(14,112))
        for bad in [torch.zeros(112,112),torch.zeros(14,112,dtype=torch.float64),torch.full((14,112),torch.nan)]:
            with self.assertRaises(ValueError):a.receive(ix,bad)
        y=self.x[0,:,ix].T
        img,_=a.receive(ix,y)
        original=img.clone()
        img.zero_()
        next_ix=a.plan()
        a.receive(next_ix,self.x[1,:,next_ix].T)
        self.assertFalse(torch.equal(img,original))
        with self.assertRaises(RuntimeError):a.receive(next_ix,y)

    def test_future_and_reset(self):
        a,_,_,_=stream(self.api,"a",self.x[:6],True)
        x=self.x[:6].clone()
        x[-1]*=-1
        b,_,_,_=stream(self.api,"a",x,True)
        self.assertTrue(torch.equal(a[0],b[0]))
        self.assertTrue(torch.equal(a[1][:-1],b[1][:-1]))
        self.assertTrue(torch.equal(a[2][:-2],b[2][:-2]))
