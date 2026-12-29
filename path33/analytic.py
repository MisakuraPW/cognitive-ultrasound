"""Known conditional laws only. No generated endpoint is labelled as a patient."""
import csv
import json
from pathlib import Path

import numpy as np

LAM = np.array([9., .25, 3., 3.])
ACTIONS = ([0, 1], [2, 3])


def grid(n, variant):
    x = np.arange(n + 1) / n
    if variant == "uniform":
        return x
    if variant == "ends":
        return (1 - np.cos(np.pi * x)) / 2
    raise ValueError(variant)


def scale(lam, rho, nfe, rule="euler", mesh="uniform", sigma=1.):
    """Eigen-scales at the endpoint of a linear Gaussian CFM ODE."""
    root = np.sqrt(lam)
    if rule == "exact":
        return root
    if rule not in ("euler", "heun") or nfe <= 0 or (rule == "heun" and nfe % 2):
        raise ValueError("NFE")
    g = grid(nfe if rule == "euler" else nfe//2, mesh)
    def drift(x, t):
        d = (sigma*(1-t))**2 + lam*t*t + 2*rho*sigma*root*t*(1-t)
        return (t*lam - (1-t)*sigma**2 + (1-2*t)*rho*sigma*root) * x/d
    x = np.ones_like(lam)*sigma
    for u, v in zip(g[:-1], g[1:]):
        k = drift(x, u)
        x = x + (v-u)*(k if rule == "euler" else (k+drift(x+(v-u)*k,v))*.5)
    return x


def gains(cov, noise=.0):
    # Trace reduction for the *optimal* posterior mean after a block of noisy reads.
    def gain(idx):
        cross = cov[..., :, idx]
        measured = cross[..., idx, :] + np.eye(len(idx))*noise
        transposed = cross.swapaxes(-2,-1)
        solved = np.linalg.pinv(measured,hermitian=True) @ transposed
        return (transposed*solved).sum((-1,-2))
    return np.stack([gain(ix) for ix in ACTIONS],-1)


def run(out):
    from cognitive_ultrasound.field_mechanism import write_json, write_rows
    rng = np.random.default_rng(81133)
    rows=[]
    for rho in (0., .1, .5, .9, 1.):
        for mesh in ("uniform","ends"):
            for rule in ("euler","heun","exact"):
                for n in ([0] if rule=="exact" else [1,2,3,4,8,16,32,64]):
                    if rule=="heun" and n%2:
                        continue
                    s = scale(LAM,rho,n,rule,mesh)
                    a,b = gains(np.diag(s*s))
                    rows.append(dict(rho=rho,grid=mesh,solver=rule,nfe=n,A=a,B=b,
                                     action="tie" if a==b else "AB"[int(a<b)],
                                     w2=np.linalg.norm(np.abs(s)-np.sqrt(LAM))))
    write_rows(out/"four_coordinates.csv",rows)
    cases = 4096
    # Isotropic residual source. Use a different eigenbasis for each fixed condition.
    # The target/action blocks are invariant to the changes in matching and solvers.
    q = np.linalg.qr(rng.normal(size=(cases,4,4)))[0]
    lam = np.exp(rng.uniform(np.log(.05),np.log(16.),size=(cases,4)))
    def matrix(s):
        return (q * (s*s)[:,None]) @ q.transpose(0,2,1)
    def rank(g):
        d = g[:,0]-g[:,1]
        return np.where(abs(d)<1.e-10,0,np.sign(d))
    target=gains(matrix(np.sqrt(lam)),.05)
    choice=rank(target)
    gap=abs(target[:,0]-target[:,1])
    def evaluate(g):
        pred=rank(g)
        wrong=(1-choice*pred)*.5
        return dict(wrong=float(wrong.mean()), tie=float((pred==0).mean()),
                    regret=float((gap*wrong).mean()),regret_rate=float((gap*wrong).sum()/gap.sum()))
    rows=[]
    for sigma in (.5,1.,2.):
        for rho in (0.,.1,.5,1.):
            for mesh in ("uniform","ends"):
                for rule in ("euler","heun"):
                    for n in (1,2,4,8,16,32):
                        if rule=="heun" and n%2:
                            continue
                        s=scale(lam,rho,n,rule,mesh,sigma)
                        rows.append(dict(source_sd=sigma,rho=rho,grid=mesh,solver=rule,nfe=n,
                            w2=np.linalg.norm(abs(s)-np.sqrt(lam),axis=1).mean(),
                            **evaluate(gains(matrix(s),.05))))
    write_rows(out/"conditional_gaussian.csv",rows)
    rows=[]
    for k in (2,4,8,16,64,256):
        # Finite ensemble uses a regularised inverse, identical innovations across models.
        for rep in range(8):
            z=rng.normal(size=(cases,k,4))
            z=z-z.mean(axis=1,keepdims=True)
            for rho in (0.,.1,1.):
                for n in (1,2,4,8):
                    s=scale(lam,rho,n)
                    x=(z*s[:,None,:]) @ q.transpose(0,2,1)
                    cov=(x.transpose(0,2,1)@x)/(k-1)
                    rows.append(dict(k=k,replicate=rep,rho=rho,nfe=n,
                                  **evaluate(gains(cov,.05))))
    write_rows(out/"finite_ensemble.csv",rows)
    summary=[]
    for r in rows:
        if r["replicate"]:
            continue
        key={k:r[k] for k in ("k","rho","nfe")}
        group=[x for x in rows if all(x[k]==v for k,v in key.items())]
        summary.append(dict(**key,**{k:np.mean([x[k] for x in group]) for k in
                                                  ("wrong","regret","regret_rate","tie")}))
    write_rows(out/"finite_summary.csv",summary)
    result=dict(scope="synthetic only, four coordinates, two equally costly actions",
                conditions=cases,reps=8,measurement_noise_variance=.05,
                exact_example=gains(np.diag(LAM)).tolist(),tie_cost="half gap",seed=81133)
    write_json(out/"analytic.json",result)
    return result
