"""Shared drawing code. SVG text uses paths for portable CJK."""
import json,os,hashlib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker as mtick
from matplotlib.colors import LinearSegmentedColormap as CM
from matplotlib import font_manager
from .records import FIG, TAB, ROOT

INK='#162E48'; SUB='#435F75'; GRID='#DDE7EE'; NAVY='#133562'
BLUE='#2164A9'; GREEN='#007C73'; ROSE='#B74737'; GOLD='#C57916'; LIGHT='#EFF5FA'
APR='#FBEDE6'; SEA='#E5F3F0'; PALETTE=[BLUE,GREEN]
diverging=CM.from_list("paired",['#A4382B','#F5CDBD','#F3F6F8','#ABDCD2','#00675D'])
darklight=CM.from_list("intensity",['#F1F7F7','#B9E1D9','#5DB6AC','#087E78','#094D54'])
face=next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','Noto Sans SC'] if any(t.name==f for t in font_manager.fontManager.ttflist)),'DejaVu Sans')
mpl.rcParams.update({'font.family':[face,'DejaVu Sans'],'axes.facecolor':'#FFFFFF','axes.edgecolor':GRID,
  'font.size':11,'text.color':INK,'axes.labelcolor':SUB,'axes.titlecolor':INK,'axes.titlelocation':'left',
  'axes.titleweight':'bold','axes.titlesize':13.3,'axes.titlepad':14,
  'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.8,
  'xtick.color':SUB,'ytick.color':SUB,'xtick.labelsize':10.5,'ytick.labelsize':10.5,
  'axes.unicode_minus':False,'axes.axisbelow':True,'svg.fonttype':'path','pdf.fonttype':42,
  'svg.hashsalt':'belief27','savefig.facecolor':'#FFFFFF','legend.frameon':False,'legend.fontsize':10.3})
def grid(a,axis='x'):
    a.grid(axis=axis,color=GRID,lw=.75)
    a.tick_params(length=0,pad=6)
    a.spines['bottom'].set_visible(False)

def limits(a,txt):
    a.set_xlabel(txt,labelpad=9,fontsize=10.5)

def dump(fig,stem):
    FIG.mkdir(exist_ok=True,parents=True)
    fig.canvas.draw()
    box=fig.get_tightbbox(fig.canvas.get_renderer())
    iw,ih=fig.get_size_inches()
    if min(box.x0,box.y0)<-.015 or box.x1>iw+.015 or box.y1>ih+.015:
        print('verify edges',stem,[round(x,2) for x in [box.x0,box.y0,box.x1,box.y1]],iw,ih)
    for ext in ('png','svg','pdf'):
        fig.savefig(FIG/(stem+'.'+ext),dpi=240,pad_inches=.04,bbox_inches='tight',
           metadata={'Creator':'SEU · cognitive ultrasound · offline evidence export'})
    plt.close(fig)

def mark(a,x,y,ci,color,kind='o',size=6):
    a.plot([ci[0],ci[1]],[y,y],lw=1.7,color=color,zorder=3)
    a.scatter([x],[y],marker=kind,s=size*size,facecolor=color,edgecolor='white',linewidth=.7,zorder=4)

def legend(a,x,y,labels):
    for i,(c,txt) in enumerate(labels):
        a.plot(x+i*.30,y,marker='o' if not i else 'D',markersize=6,color=c,ls='',transform=a.transAxes,clip_on=False)
        a.text(x+i*.30+.033,y,txt,transform=a.transAxes,ha='left',va='center',color=SUB,fontsize=10.3)
def paired(a,metric,tasks,keys,labels,limits_,ticks,title,fmt='{:+.2f}',dec='%'):
    a.set_title(title,pad=31)
    legend(a,.014,1.048,[(BLUE,'单条候选'),(GREEN,'整组候选')])
    a.axvline(0,color=INK,lw=.95,zorder=0)
    labelspace=(limits_[1]-limits_[0])*.038
    for i,key in enumerate(keys):
        for j,task in enumerate(tasks):
            m=metric(task,key)
            x=m['relative_pct'];lo,hi=m['pct_ci']
            y=(len(keys)-1-i)+(.14 if j==0 else -.14)
            c=PALETTE[j]
            mark(a,x,y,(lo,hi),c,kind='o' if j==0 else 'D',size=7.4)
            a.text(hi+labelspace,y,fmt.format(x)+dec,va='center',ha='left',color=c,fontsize=10.3)
    a.set(ylim=(-.5,len(keys)-.5),xlim=limits_,yticks=np.arange(len(labels)),yticklabels=labels[::-1],xticks=ticks)
    grid(a)
    a.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x,_:('%.2f'%x).rstrip('0').rstrip('.')+dec))

def heatmap(a,cells,fmt,title,vmin,vmax,cmap,labels,cols):
    a.imshow(cells,vmin=vmin,vmax=vmax,cmap=cmap,aspect='auto')
    a.set_title(title)
    for i,row in enumerate(cells):
        for j,x in enumerate(row):
            high=(abs(x)>=vmax*.77) if vmin<0 else ((x-vmin)/(vmax-vmin)>.62)
            label=fmt.format(x) if abs(x)>1e-7 else '0.00%'
            a.text(j,i,label,ha='center',va='center',weight='bold',fontsize=11.0,color='white' if high else INK)
    a.set(yticks=range(len(labels)),yticklabels=labels,xticks=range(len(cols)),xticklabels=cols)
    a.tick_params(length=0,pad=7)
    a.set_xticks(np.arange(.5,len(cols)-.5),minor=True);a.set_yticks(np.arange(.5,len(labels)-.5),minor=True)
    a.grid(which='minor',color='white',linewidth=3)
    a.tick_params(which='minor',length=0);a.spines['bottom'].set_visible(False)
