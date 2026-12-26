"""Offline visual audit of the locked transfer models on their observed test data."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from .base import INK, SUB, GREEN, BLUE, GOLD, ROSE, LIGHT, grid, dump
from .transfer_tables import DOMAINS,sheet,by_group

def differences():
    """Pair two interventions inside every independent unit. No pooled scale across modalities."""
    fig,axes=plt.subplots(1,2,figsize=(12,3.9))
    for d,ax in zip(DOMAINS,axes):
        s=sheet(d)
        mr=d=='mr'
        keys=['active_now','random_now','active_lag']
        ref=np.asarray([[i['psnr'] for i in s.units[k]] for k in keys])
        u=np.stack([ref[0]-ref[1],ref[2]-ref[0]])
        n=u.shape[1]
        ax.axhline(0,color=INK,lw=1)
        x=np.arange(n)
        for i,(v,col,label) in enumerate(zip(u,(BLUE,GREEN),('主动减随机','延时减即时'))):
            xp=x+(-.15 if i==0 else .15)
            ax.vlines(xp,0,v,color=col,alpha=.63,linewidth=1.4)
            ax.scatter(xp,v,color=col,edgecolor='white',linewidth=.65,
                s=30 if mr else 46,label=label,marker='o' if i==0 else 'D',zorder=4)
        ax.set_title('OCMR　/　27 个测试文件' if mr else 'Technion　/　6 名留出受试者',pad=10)
        ax.set_xlim(-.7,n-.3)
        ticks=[0,4,9,14,19,24,26] if mr else list(range(n))
        ax.set_xticks(ticks,[str(k+1) if mr else chr(65+k) for k in ticks])
        ax.set_ylabel('配对 PSNR 变化（dB）')
        ax.set_xlabel('文件顺序' if mr else '受试者',labelpad=7)
        ax.margins(y=.18)
        grid(ax,'y')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.),
               ncol=2,columnspacing=2.4,handletextpad=.45,fontsize=11)
    fig.subplots_adjust(left=.08,right=.992,bottom=.21,top=.77,wspace=.26)
    dump(fig,'10_换选与延时的组内差值')

def sample(dom):
    s=sheet(dom)
    ex=s.example
    frames=ex['images']; mr=dom=='mr'
    cols=['全测量 RSS' if mr else 'DAS 参考','同掩膜零填充' if mr else '同掩膜插值','主动 · 即时','主动 · 延时一帧']
    fig=plt.figure(figsize=(11.9,5.05 if mr else 6.3))
    block=fig.add_gridspec(2,4,height_ratios=[1.65 if mr else 2.45,1],
                           top=.918,bottom=.112,left=.06,right=.988,wspace=.18,hspace=.49 if mr else .39)
    for i,(a,t) in enumerate(zip(frames,cols)):
        ax=fig.add_subplot(block[0,i])
        ax.imshow(a,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        ax.set_axis_off(); ax.set_title(t,loc='center',fontsize=13,pad=8)
    for i,key in enumerate(('mask','random')):
        m=ex[key].astype('uint8')
        n,w=m.shape
        if mr:m[:,w//2-5:w//2+5]=2
        ax=fig.add_subplot(block[1,2*i:2*i+2])
        ax.imshow(m,aspect='auto',cmap=ListedColormap([LIGHT,BLUE if i==0 else '#647F99',GOLD]),
                  vmin=0,vmax=2,interpolation='nearest',extent=(-.5,w-.5,n+.5,.5))
        ax.set_title('每次主动采集的位置' if not i else '同预算随机回放的位置',pad=9,fontsize=12)
        t=int(ex['t'])+1
        ax.plot(-.5,t,marker='>',ms=7,color=ROSE,clip_on=False)
        ax.set_yticks([1,t,n],[1,t,n])
        ax.set_xticks([0,(w-1)//4,w//2,(w-1)*3//4,w-1])
        ax.tick_params(length=0,pad=6)
        ax.set_xlabel('相位编码位置 ky' if mr else '发射编号',labelpad=3)
        ax.set_ylabel('时相' if mr else '帧',labelpad=3)
        ax.spines['bottom'].set_visible(False)
    dump(fig,'12_OCMR样例与逐时相采集' if mr else '11_Technion样例与逐帧采集')

def story():
    # Fixed samples (first sequence, middle time), unchanged gray levels for each method.
    # For the action strips time flows downwards. All columns are at their native indices.
    fig=plt.figure(figsize=(11.9,4.65))
    for i,(title,x) in enumerate(zip(['采集序列','同掩膜直接读出','主动 · 即时','主动 · 等一帧','全测量参考'],[.103,.303,.497,.692,.89])):
        fig.text(x,.945,title,ha='center',va='center',fontsize=13,color=INK,weight='bold')
    for i,dom in enumerate(DOMAINS):
        s=sheet(dom)
        e=s.example
        rf=dom=='rf'
        y=.657 if rf else .196
        a=fig.add_axes([.009,y-.108,.186,.145])
        m=e['mask'].astype(int)
        if not rf:
            w=m.shape[1]
            m[:,w//2-5:w//2+5]=2
        a.imshow(m,interpolation='nearest',aspect='auto',cmap=ListedColormap([LIGHT,BLUE,GOLD]),vmin=0,vmax=2)
        a.plot(-.65,int(e['t']),marker='>',ms=6,color=ROSE,clip_on=False)
        a.set_axis_off()
        fig.text(.103,y+.138,'Technion' if rf else 'OCMR',fontsize=13.5,weight='bold',color=GREEN,ha='center')
        tp=int(e['t'])
        label='第 '+str(tp+1)+(' 帧' if rf else ' 时相')+' · '+str(int(e['mask'][tp].sum()))+' / '+str(m.shape[1])
        fig.text(.103,y+.074,label,fontsize=11.7,ha='center')
        fig.text(.103,y-.169,'发射位置' if rf else '相位编码位置',fontsize=11.2,ha='center',color=SUB)
        for j,(k,x) in enumerate(zip((1,2,3,0),(.303,.497,.692,.89))):
            h=.433 if rf else .318
            g=fig.add_axes([x-.091,y-h/2,.182,h])
            g.imshow(e['images'][k],cmap='gray',vmin=0,vmax=255,interpolation='nearest')
            g.set_axis_off()
    fig.add_artist(plt.Line2D([.01,.99],[.406,.406],lw=.72,color='#BFCFD9',transform=fig.transFigure))
    dump(fig,'15_两个测量域的输入与读出')

def learn():
    fig,axes=plt.subplots(1,2,figsize=(11.9,3.65))
    for dom,a in zip(DOMAINS,axes):
        mr=dom=='mr'
        s=sheet(dom); folds=by_group(s.curves,'fold')
        colors=[BLUE,GREEN,GOLD,ROSE,'#7758A1','#386779']
        warm=3 if mr else 6
        a.axvspan(.5,warm+.5,color=LIGHT)
        for i,(key,rs) in enumerate(folds.items()):
            x=np.array([int(v['epoch']) for v in rs])
            ver=s.full['folds'][key]['locked']
            keep=int(ver['epoch'])
            if mr:
                for metric,c,title in [('now',BLUE,'即时'),('lag',GREEN,'延时一帧')]:
                    y=np.array([float(v[metric]) for v in rs])
                    a.plot(x,y,lw=1.7,color=c,label=title)
                    a.plot(keep,y[keep-1],'o',markeredgecolor='white',ms=7.8,color=c)
                a.axvline(keep,ls=(0,(2,2)),lw=.9,color=SUB)
            else:
                y=np.array([float(v['validation']) for v in rs])
                a.plot(x,y,lw=1.3,color=colors[i],label=key.upper())
                a.plot(keep,y[keep-1],'o',markeredgecolor='white',ms=7,color=colors[i])
        a.set_title('OCMR　/　验证集的两种读出' if mr else 'Technion　/　六折验证均分',fontsize=12.6,pad=35)
        a.set_xlabel('训练轮次',labelpad=5); a.set_ylabel('验证 PSNR（dB）')
        a.set_xlim(.5,len(x)+.6)
        a.set_xticks([1,3,6,12,18,24] if mr else [1,6,12,24,36,48])
        grid(a,'y')
        a.legend(loc='lower left',ncol=2 if mr else 6,bbox_to_anchor=(-.02,1.),handlelength=1.2,
                 columnspacing=1.0,handletextpad=.38,fontsize=10.)
    fig.subplots_adjust(top=.778,left=.071,right=.988,bottom=.19,wspace=.28)
    dump(fig,'13_训练进程与验证择权')

def coverage():
    fig,axes=plt.subplots(1,2,figsize=(11.9,3.6))
    for dom,a in zip(DOMAINS,axes):
        t=sheet(dom)
        for arm,c,l,mark in [('active',BLUE,'主动','o'),('random',SUB,'同预算随机','^')]:
            parts=t.parts[arm][0]
            x=[r['free_overlap']*100 for r in parts]; y=[r['free_coverage']*100 for r in parts]
            a.scatter(x,y,c=c,edgecolor='white',s=53 if dom=='rf' else 35,alpha=.9,marker=mark,label=l,linewidth=.45)
        a.set_title('Technion　/　全部 140 个发射' if dom=='rf' else 'OCMR　/　剔除强制采集的中心 10 条',pad=8,fontsize=12.2)
        a.set(xlim=(-2,102),ylim=(-2,105),xticks=[0,20,40,60,80,100],yticks=[0,25,50,75,100])
        grid(a,'both')
        a.set_xlabel('相邻两帧的重复率（%）',labelpad=4)
        a.set_ylabel('整段覆盖比例（%）')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.),
               ncol=2,handletextpad=.45,columnspacing=2.,fontsize=10.5)
    fig.subplots_adjust(left=.07,right=.982,bottom=.2,top=.773,wspace=.26)
    dump(fig,'14_自由测量的重复与覆盖')

if __name__=='__main__':
    differences()
    for dom in DOMAINS:sample(dom)
    learn();coverage();story()
