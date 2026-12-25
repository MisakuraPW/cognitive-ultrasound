"""E0: enumerate entire observation trees of finite dynamical laws in float64."""
import itertools
from pathlib import Path
import numpy as np
from .field_mechanism import write_rows

STATS = ('mean','positive','second')


def system(mode):
    # hidden phase, persistent/flip direction, fixed subject offset
    states = list(itertools.product(range(8), (-1,1), (-1,1)))
    P = np.zeros((32,32))
    for i,(p,d,a) in enumerate(states):
        speed = 0 if mode=='static' else 1
        turn = .14 if mode in ('modes','individual') else 0.
        jitter = .25 if mode=='random' else 0.
        for dd,w in [(d,1-turn),(-d,turn)]:
            for step,r in [(speed,1-jitter),(0,jitter/2),(2,jitter/2)]:
                sign = dd if mode in ('modes','individual') else 1
                P[i,states.index(((p+step*sign)%8,dd,a))] += w*r
    x = np.array([.62*np.cos((p+.2)*np.pi/4)+(.31*a if mode=='individual' else 0)
                  for p,d,a in states])
    # Conditional on state, sensors are independent Bernoulli trials.
    return P, np.stack([x,x>0,x*x],1), .5+.43*x


def tree(mode,schedule):
    P,f,q = system(mode)
    mass = np.ones((1,32))/32
    rows,paths = [],[]
    for t,k in enumerate(schedule):
        w = mass.sum(1)
        old = (mass@f)/w[:,None]
        prior = mass@P
        pred = (prior@f)/w[:,None]
        V = (prior@(f*f))/w[:,None]-pred**2
        motion = (mass@(P@(f*f)-2*f*(P@f)+f*f))/w[:,None]
        like = np.array([np.prod([q if b else 1-q for b in bits],axis=0)
                         for bits in itertools.product((0,1),repeat=k)]) if k else np.ones((1,32))
        child = prior[:,None,:]*like
        prob = child.sum(2)
        post = (child@f)/prob[:,:,None]
        V2 = (child@(f*f))/prob[:,:,None]-post**2
        D = pred-old
        U = post-pred[:,None,:]
        loss = V[:,None,:]-V2
        def cond(x):
            return (prob[:,:,None]*x).sum(1)/w[:,None]
        def avg(x):
            return (cond(x)*w[:,None]).sum(0)
        M = dict(D2=w@(D*D),U2=avg(U*U),cross=avg(2*D[:,None,:]*U),
                 total=avg((D[:,None,:]+U)**2),motion2=w@motion,
                 predictable_gap=w@(motion-D*D),variance_drop=avg(loss),
                 expected_pre=w@V,expected_post=avg(V2),
                 variance_rise_probability=avg(loss < -1e-12),
                 max_single_gap=np.abs(loss-U*U).max((0,1)),
                 max_cond_U=np.abs(cond(U)).max(0),
                 max_cond_gap=np.abs(cond(loss-U*U)).max(0))
        mass = child.reshape(-1,32)
        err = max(abs(mass.sum()-1),M['max_cond_U'].max(),M['max_cond_gap'].max(),
                  abs(M['cross']).max(),abs(M['total']-M['D2']-M['U2']).max())
        if err>1e-11:
            raise ArithmeticError(err)
        for j,s in enumerate(STATS):
            rows.append(dict(mode=mode,t=t+1,sensors=k,stat=s,paths=len(mass),
                             error=err,**{key:v[j] for key,v in M.items()}))
            # first lexicographic child of the all-zero observation path
            paths.append(dict(mode=mode,t=t+1,stat=s,p=prob[0,0],D=D[0,j],
                              U=U[0,0,j],var_drop=loss[0,0,j],U2=U[0,0,j]**2))
    return rows,paths


def main():
    rows,paths=[],[]
    for mode,plan in itertools.product(('static','period','random','modes','individual'),
                                       ('baseline','pause','extra')):
        sched=[1]*10
        sched[4:7]=[dict(baseline=1,pause=0,extra=2)[plan]]*3
        a,b=tree(mode,sched)
        for result,data in [(rows,a),(paths,b)]:
            result.extend(dict(plan=plan,**r) for r in data)
    write_rows(Path('exact.csv'),rows)
    write_rows(Path('zero_path.csv'),paths)
    print('EXACT_OK',len(rows),max(r['error'] for r in rows))


if __name__=='__main__':
    main()
