"""Paper-independent mechanism figures from locked data."""
from .base import *
from .records import data,score,earlier,binding,evi,td,PAIRS,save_csv
from ..events import plan

def geometry():
    f,ax=plt.subplots(1,2,figsize=(12.4,3.0))
    f.subplots_adjust(left=.107,right=.99,top=.83,bottom=.195,wspace=.38)
    for b,a in enumerate(ax):
        d=plan(37,b)
        a.set_title(['A    预排 13 条，再补左或右 1 条','B    两组互斥方案，各 14 条'][b])
        for y in [0,1,2,3]:
            a.hlines(y,-.5,111.5,color=GRID,zorder=0,lw=1.3)
        for x in d['target']:
            a.axvspan(x-.48,x+.48,color=GOLD,alpha=.13,lw=0)
        for t,y,c in [('history',3,SUB),('S',2,'#92A6B3'),('S',1,'#92A6B3'),('A',2,BLUE),('B',1,GREEN)]:
            a.vlines(d[t],y-.23,y+.23,color=c,lw=2.1)
        a.scatter(d['target'],[0]*4,s=32,marker='D',color=GOLD,edgecolor='white',linewidth=.45)
        a.set(ylim=(-.4,3.44),xlim=(-1,112),yticks=[3,2,1,0],yticklabels=['已知历史','方案 A','方案 B','共同目标'],
              xticks=[0,18,37,55,74,93,111])
        a.tick_params(length=0,pad=6)
        a.set_xlabel('极坐标列号',labelpad=6)
        a.spines['bottom'].set_visible(False)
    dump(f,'01_action_geometry')

def forest():
    fig,ax=plt.subplots(1,2,figsize=(12.4,3.96))
    fig.subplots_adjust(left=.11,bottom=.19,top=.77,right=.98,wspace=.42)
    paired(ax[0],lambda t,k:score(t,k)['paired']['past-latest'],['e7','e7wide'],
          ['late','now','next','rest'],['回看 t','当帧 t+1','预测 t+2','其余列 t+1'],
          (-.14,2.97),[0,.5,1,1.5,2.0,2.5],'A    新读数的价值集中在哪些目标上？')
    paired(ax[1],lambda t,k:binding(t)['cues']['paired']['past-'+k],['e7','e7wide'],
          ['amplitude','innovation','standard','latest'],['幅度差','变化幅度差','标准化后','完整特征'],
          (-.27,2.98),[0,.5,1,1.5,2,2.5],'B    只加一个标量，能保留多少收益？')
    for a in ax:
        limits(a,'相对只看较早历史的 MSE 降幅')
    dump(fig,'03_value_by_time')

def thermal(letter):
    f,ax=plt.subplots(1,2,figsize=(12.4,2.82))
    f.subplots_adjust(left=.116,bottom=.17,top=.79,right=.977,wspace=.4)
    stems=['e7','e7wide'] if letter==7 else ['e8r','e8wide']
    for i,stem in enumerate(stems):
        x=[r for r in data(stem[:2],stem+'/cells.csv') if r['split']=='test' and r['metric']=='now']
        assert len(x)==9
        a1,b1=('past','latest') if letter==7 else ('old','new')
        z={d['cell']:100*(1-float(d[b1])/float(d[a1])) for d in x}
        matrix=np.array([[z['p%d_d%d'%(p,h)] for h in (16,40,64)] for p in (26,37,46)])
        heatmap(ax[i],matrix,'{:+.2f}%',('A    单条候选' if i==0 else 'B    整组候选')+'    /    '+('加入本次读数' if letter==7 else '更新秩配对'),
           0 if letter==7 else -4,4,darklight if letter==7 else diverging,['26 与 85','37 与 74','46 与 65'],['深度 16–39','40–63','64–87'])
    dump(f,'04_local_map' if letter==7 else '07_coupling_map')

def reversal():
    f,axes=plt.subplots(1,2,figsize=(12.4,3.6))
    f.subplots_adjust(left=.112,right=.97,top=.765,bottom=.18,wspace=.39)
    for i,(a,s) in enumerate(zip(axes,['e7','e7wide'])):
        d=binding(s)
        names={'ab':'A → B','ba':'B → A','aa':'A → A','bb':'B → B'}
        vals=[next(y for y in d['switches'] if y['label']==k) for k in ['aa','ba','ab','bb']]
        a.set_title('AB'[i]+'    '+PAIRS[s]+'候选',pad=32)
        grid(a)
        a.axvline(0,color=INK,lw=.9)
        for y,u in zip([3,2,1,0],vals):
            c=BLUE if u['label'].endswith('a') else GREEN
            if y in (2,1):a.axhspan(y-.45,y+.45,color=LIGHT,zorder=-1,lw=0)
            mark(a,u['observed']*1000,y,(u['lower']*1000,u['upper']*1000),c,size=8.5)
        a.set(yticks=[3,2,1,0],yticklabels=[names[u['label']]+'    %5.2f%%'%(100*u['mass']) for u in vals],ylim=(-.48,3.48))
        a.text(.02,1.025,'←  B 的误差更低',va='bottom',color=GREEN,transform=a.transAxes,fontsize=10)
        a.text(.99,1.025,'A 的误差更低  →',va='bottom',ha='right',color=BLUE,transform=a.transAxes,fontsize=10)
        a.set_xlabel('实际损失差  B − A   (×10⁻³)',labelpad=9)
    dump(f,'02_preference_reversals')

def timing():
    f,ax=plt.subplots(1,2,figsize=(12.4,3.24))
    f.subplots_adjust(left=.081,bottom=.225,top=.82,right=.99,wspace=.27)
    for i,(a,stem) in enumerate(zip(ax,['e7','e7wide'])):
        q=data('evidence','evidence/sequence%d.csv'%i)
        u=[int(row['t']) for row in q];v,z=[np.array([float(row[key])*1000 for row in q]) for key in ('older','updated')]
        swap=(v>0)!=(z>0)
        a.axhline(0,color=INK,lw=.8)
        a.plot(u,v,lw=1.2,color='#7890AD',label='只看较早历史')
        a.plot(u,z,lw=1.35,color=GREEN,label='加入当前读数')
        a.scatter(np.array(u)[swap],z[swap],color=ROSE,s=17,edgecolor='white',linewidth=.35,zorder=5,label='选择改变')
        a.set(xlim=(u[0],u[-1]),xlabel='决策帧 t')
        a.set_title('AB'[i]+'    '+PAIRS[stem]+'候选    /    %d 次换向，%d 个决策点'%(sum(swap),len(u)))
        grid(a,'y')
        if not i:a.set_ylabel('预估损失差  B − A  (×10⁻³)')
    dump(f,'05_trace')

def joint():
    f,ax=plt.subplots(1,2,figsize=(12.4,3.73))
    f.subplots_adjust(left=.146,bottom=.205,top=.755,right=.977,wspace=.54)
    for i in range(2):
        a=ax[i]
        def m(t,k):return score(t)['paired'][k]
        if not i:
            paired(a,m,['e8r','e8wide'],['ind_log-old_log','ind_mse-old_mse','coin-old'],
                    ['条件对数损失','候选条件 MSE','行动 MSE'],
                    (-2,50),[0,10,20,30,40],'A    保留旧配对相对独立配对',fmt='{:+.2f}')
        else:
            paired(a,m,['e8r','e8wide'],['old_log-new_log','old_mse-new_mse','old-new'],
                    ['条件对数损失','候选条件 MSE','行动 MSE'],
                    (-.64,.60),[-.6,-.3,0,.3,.6],'B    再更新配对相对保留旧配对',fmt='{:+.3f}')
        limits(a,'相对降幅，正值表示改善')
    dump(f,'06_pairing')

def calibration():
    fig,ax=plt.subplots(1,2,figsize=(12.4,3.14))
    fig.subplots_adjust(left=.085,right=.98,top=.82,bottom=.21,wspace=.29)
    for i,(a,stem) in enumerate(zip(ax,['e7','e7wide'])):
        z=binding(stem)['calibration']
        x,y,lo,hi=[np.array([r[key] for r in z])*1000 for key in ('predicted','observed','lower','upper')]
        lb=min(x.min(),lo.min())-.22;ub=max(x.max(),hi.max())+.20
        grid(a,'both');a.axhline(0,color=INK,lw=.6);a.axvline(0,color=INK,lw=.6)
        a.plot([lb,ub],[lb,ub],ls='--',color='#7991A7',lw=1.25)
        a.errorbar(x,y,yerr=[y-lo,hi-y],color=PALETTE[i],fmt='o',lw=1.4,ms=6,mec='white',mew=.6,ecolor=PALETTE[i])
        a.set(xlim=(lb,ub),ylim=(lb,ub),xlabel='预测损失差  B − A  (×10⁻³)')
        if not i:a.set_ylabel('实际损失差  B − A  (×10⁻³)')
        a.set_title('AB'[i]+'    '+PAIRS[stem]+'候选')
    dump(fig,'08_calibration')

def coverage():
    f,ax=plt.subplots(1,2,figsize=(12.4,3.0))
    f.subplots_adjust(left=.087,right=.986,top=.82,bottom=.2,wspace=.26)
    profiles=earlier()['warm_counts']
    for i,t in enumerate(['TD','TDP']):
        a=ax[i]
        u=np.array(next(s for s in profiles if s['version']==t)['hits'])/87667*100
        a.bar(np.arange(112),u,color=PALETTE[i],width=.86,edgecolor='none')
        a.axhline(12.5,color=ROSE,ls=(0,(3,2)),lw=1.05)
        a.set(xlim=(-1,112),xticks=[0,20,40,60,80,100,111],xlabel='极坐标列号')
        a.set_title('AB'[i]+'    '+t+'     /     500 段测试视频')
        grid(a,'y');a.yaxis.set_major_formatter(mtick.PercentFormatter(100,decimals=0))
        if not i:a.set_ylabel('暖帧选中频率')
    b=max(a.get_ylim()[1] for a in ax)
    for a in ax:a.set_ylim(0,b)
    dump(f,'09_TD_coverage')

if __name__=='__main__':
    geometry(); forest();thermal(7);thermal(8);reversal();calibration();timing();joint();coverage()
