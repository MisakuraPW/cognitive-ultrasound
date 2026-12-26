"""Single-column version of the same two replayed decisions, at 3.25 inches."""
import numpy as np
from .teaser import Art, INK, GREY, RULE, NAME, COL, obs, header_choice, crop_echo, data, verify, fmt_mse


def render(cn=False):
    a=data("teaserpixel","teaser/pixel.npz")
    info=data("teaserpixel","teaser/pixel_lock.json")
    d=Art(185,cn,width=234)
    t=d.lang
    d.line(117,1,117,58,'#D6DFE4')
    d.line(117,75,117,163,'#D6DFE4')
    d.text(117,175,'MSE × 10³',8.2,GREY)
    for n,x in ((1,57),(0,177)):
        action=1-n
        frame=info['t'][n]+1
        d.text(x-24,7,t('Frame '+str(frame),'第 '+str(frame)+' 帧'),9.1,INK,True)
        d.text(x+31,7,t('Plan','选线'),8.5,GREY,True)
        for j,u in enumerate(['t−2','t−1','t']):
            d.text(x-43+19*j,19,u,8.0,GREY,j==2)
        obs(d,a['hist'][n],x-50.5,28,53,28)
        header_choice(d,x+31,35,n,action,50)
        d.text(x+31,53,t('Pick ','改采 ')+NAME[action],8.4,COL[action],True)
        crop_echo(d,a['ref'][n],x,76,76,action)
        sq=np.square(a['pixel'][n]-a['true'][n])
        for j,dx in ((0,-23),(1,23)):
            d.text(x+dx,175,fmt_mse(sq[j].mean()),10.,COL[j] if j==action else GREY,j==action)
            if j==action:
                d.line(x+dx-10,181.5,x+dx+10,181.5,COL[j],1.1)
    d.line(1,66,62,66,RULE,.78,ls=(0,(2.3,2)))
    d.line(172,66,233,66,RULE,.78,ls=(0,(2.3,2)))
    d.text(117,66,t('Next frame · offline replay','下一帧 · 离线回放'),8.3,GREY,True)
    d.write('Fig1_onecol_zh' if cn else 'Fig1_onecol')


if __name__=='__main__':
    verify()
    for cn in (False,True):
        render(cn)
