"""A paired decision illustrated entirely with held-out measurements.

Figure uses 6.75 inches = 486 pt. Spatial positions are zero-based in all files.
Signals come from the same video at two distinct moments; both actions are scored
on the exact same hidden targets, never on their measured columns.
"""
import math
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon,FancyArrowPatch
from scipy.ndimage import map_coordinates
from .records import data,ROOT,save_csv
from ..teaser import CFG,P,Q,TARGET

OUT=ROOT/'Figure1'
W=486.
INK='#152834'; GREY='#486071'; RULE='#A7B4BD'; LIGHT='#EAF0F2'
A='#00756F'; B='#BC4E17'; GLOW=('#49E3CA','#FFA869')
COL=(A,B)
NAME=['A','B']
mpl.rcParams.update({'font.family':['Arial','Microsoft YaHei','DejaVu Sans'],'font.size':8.5,
   'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'svg.hashsalt':'E7-paired-2026',
   'image.composite_image':False,'axes.unicode_minus':True,'path.simplify':False,
   'text.usetex':False,'savefig.facecolor':'white'})

def theta(column):
    return (np.asarray(column)/111.-.5)*np.pi/2

def at(x,y,r,c):
    return x+np.sin(theta(c))*r,y+np.cos(theta(c))*r

def sector(raw,scale):
    # Native polar depths 0..111, angle -45..+45 deg. No intensity remapping.
    a=np.linspace(-math.sqrt(.5),math.sqrt(.5),int(2*math.sqrt(.5)*scale))
    b=np.linspace(0,1,scale)
    xx,yy=np.meshgrid(a,b)
    t=np.arctan2(xx,yy)/(np.pi/2)+.5
    d=np.hypot(xx,yy)
    vis=(t>=0)&(t<=1)&(d<=1)
    val=map_coordinates(raw,[111*d,111*t],order=1,mode='nearest')
    return np.stack([val,val,val,vis],axis=2).clip(0,1)

class Art:
    def __init__(self,height,cn=False,width=W):
        self.height=height;self.cn=cn;self.texts=[]
        self.fig=plt.figure(figsize=(width/72.,height/72),dpi=144)
        self.ax=self.fig.add_axes([0,0,1,1])
        self.ax.set(xlim=(0,width),ylim=(height,0),aspect='equal');self.ax.axis('off')
    def lang(self,en,cn):return cn if self.cn else en
    def text(self,x,y,s,size=8.5,color=INK,bold=False,align='center',**kw):
        obj=self.ax.text(x,y,s,fontsize=size,color=color,ha=align,va='center',
             fontweight='bold' if bold else 'normal',zorder=20,**kw)
        self.texts.append(obj)
    def line(self,x1,y1,x2,y2,color=RULE,lw=.6,**kw):
        kw.setdefault('zorder',6)
        return self.ax.plot([x1,x2],[y1,y2],color=color,lw=lw,solid_capstyle='round',**kw)
    def rect(self,x,y,w,h,fg='none',bg='none',lw=.6,z=5):
        self.ax.add_patch(Rectangle((x,y),w,h,edgecolor=fg,facecolor=bg,lw=lw,zorder=z))
    def arr(self,x,y,x1,y1,col=INK,scale=7,lw=1.15):
        a=FancyArrowPatch((x,y),(x1,y1),linewidth=lw,arrowstyle='-|>',shrinkA=0,shrinkB=0,
            color=col,zorder=7,mutation_scale=scale)
        self.ax.add_patch(a)
    def img(self,x,y,w,h,a):
        self.ax.imshow(a,cmap='gray',vmin=0,vmax=1,interpolation='nearest',
                       extent=(x,x+w,y+h,y),aspect='auto',zorder=2)
    def label(self,x,y,i,size=9):
        self.text(x,y,NAME[i],size,COL[i],True)
    def write(self,f):
        OUT.mkdir(exist_ok=True,parents=True)
        self.fig.canvas.draw(); renderer=self.fig.canvas.get_renderer()
        boxes=[v.get_window_extent(renderer) for v in self.texts]
        for i,b in enumerate(boxes):
            if b.x0<-.2 or b.x1>self.fig.bbox.width+.2 or b.y0<-.2 or b.y1>self.fig.bbox.height+.2:
                print('Canvas overflow',f,self.texts[i].get_text())
            for j,d in enumerate(boxes[:i]):
                if b.shrunk(.98,.8).overlaps(d.shrunk(.98,.8)):
                    print('Check spacing',f,self.texts[i].get_text(),self.texts[j].get_text())
        for ext in ('pdf','svg','png'):
            self.fig.savefig(OUT/(f+'.'+ext),dpi=600,metadata={'Creator':'Experimental visualization'})
        plt.close(self.fig)

def obs(d,hist,x,y,w,h):
    # Anchors in ascending angular order. Whitespace separates different times.
    assert CFG['history'][:4]==[34,40,77,71]
    seg=(w-10)/3
    for t in range(3):
        xx=x+(seg+5)*t
        for j in range(2):
            dx=(seg-1)*.5
            ids=[[0,1],[3,2]][j]
            inp=hist[t,40:64][:,ids]
            d.img(xx+j*(dx+1),y,dx,h,inp)
            d.line(xx+j*(dx+1),y-.8,xx+j*(dx+1)+dx,y-.8,COL[j],1.55)
        if t==2:
            d.rect(xx-1.6,y-2.7,seg+3.2,h+4.3,INK,lw=.72)
def geometry(d,x,y,r):
    pts=np.linspace(0,111,161)
    def slab(a,b,l,r):
        return np.vstack([np.stack(at(x,y,r,a),1),np.stack(at(x,y,l,b[::-1]),1)])
    def shape(path,c,edge='none',lw=0,z=0):
        d.ax.add_patch(Polygon(path,facecolor=c,edgecolor=edge,lw=lw,closed=True,zorder=z))
    shape(slab(pts,pts,4,r),'#EFF3F5','#8FA3AB',.63)
    for j,k in enumerate([P,Q]):
        a=np.linspace(k-5,k+5,20)
        shape(slab(a,a,r*.09,r),('#CBECE6','#F7E2D1')[j])
    for rr in [39.5,63.5]:
        dx,dy=at(x,y,r*rr/111,pts)
        d.ax.plot(dx,dy,color='#AABBC2',lw=.56,ls=(0,(1.3,1.8)),zorder=1)
    for k in CFG['S']:d.line(*at(x,y,6,k),*at(x,y,r,k),'#7790A0',.67)
    for j,k in enumerate((P,Q)):
        d.line(*at(x,y,6,k),*at(x,y,r,k),COL[j],1.85)
        a,b=at(x,y,r+9,k)
        d.text(a,b,NAME[j],10,COL[j],True)
    # Symbolic probe centered on the fixed transmit fan.
    d.rect(x-7,y-4.5,14,8,bg=INK)
    d.line(x-7,y+6,x+7,y+6,INK,2.2)
    d.line(x-3.8,y-2.5,x+3.8,y-2.5,'#BFD0DB',1.2)

def crop_echo(d,im,x,y,r,choice):
    side=r/np.sqrt(2)
    d.img(x-side,y,side*2,r,sector(im,710))
    for j,k in enumerate((P,Q)):
        on=j==choice
        color=GLOW[j]
        d.line(*at(x,y,1.4,k),*at(x,y,r-1,k),color,1.35 if on else .73,
               ls='-' if on else (0,(2,1.7)))
        a=np.linspace(k-3.4,k+3.4,11)
        path=np.vstack([np.stack(at(x,y,r*39.5/111,a),1),np.stack(at(x,y,r*63.5/111,a[::-1]),1)])
        d.ax.add_patch(Polygon(path,closed=True,fill=False,edgecolor=color,lw=1.05,zorder=9))
        dx,dy=at(x,y,r+8,k)
        d.label(dx,dy,j,8.8)

def header_choice(d,p,py,a,b,width=55):
    x1=p-width/2+8; x2=p+width/2-8
    d.label(x1,py,a,13)
    d.arr(x1+9,py,x2-9,py,COL[b],9,1.4)
    d.label(x2,py,b,15)

def render(cn=False):
    d=Art(194,cn);t=d.lang
    a=data("teaserpixel","teaser/pixel.npz")
    info=data("teaserpixel","teaser/pixel_lock.json")
    for x,txt in [(2,t('(a)  One free line','(a)  还剩一条线')),
        (115,t('(b)  Echoes revise the plan','(b)  新回波改变选线')),
        (256,t('(c)  Frame t + 1','(c)  下一帧参考')),
        (375,t('(d)  Error','(d)  误差'))]:
        d.text(x,7,txt,9.3,INK,True,'left')
    d.text(482,7,'MSE × 10³',8.2,GREY,False,'right')
    d.line(108,1,108,192,'#BBC7CE',.61)
    d.line(249,1,249,192,'#566875',.72,ls=(0,(3.2,2.4)))
    d.text(52,22,t('14 of 112 lines','从 112 列取 14 列'),8.45,GREY)
    geometry(d,53,45,69)
    for off,col,name,thick in [
        (143,'#7790A0',t('13 shared lines','13 条公共线'),1.1),
        (161,A,t('A   Line 37','A   第 37 列'),1.6),
        (179,B,t('B   Line 74','B   第 74 列'),1.6)]:
        d.line(5,off,17,off,col,thick)
        d.text(23,off,name,8.65,INK if thick<1.3 else col,thick>1.3,'left')
    for j,x in enumerate([123.5,146,168.8]):d.text(x,22,['t − 2','t − 1','t'][j],8.35,GREY,j==2)
    d.text(215,22,t('Prior     New','原选     新选'),8.25,GREY)
    d.text(309,22,t('Offline reference','事后核对'),8.25,GREY)
    for j,x in enumerate((399,455)):
        d.text(x,22,t('If ','若采 ')+NAME[j],8.6,COL[j],True)
    for n,y in zip((1,0),[31.8,115]):
        obs(d,a['hist'][n],116,y+5,61.5,47)
        header_choice(d,215,y+27,n,1-n,53)
        d.text(147,y+65,t('Frame ','第 ')+str(info['t'][n]+1)+t('',' 帧'),8.4,GREY)
        d.text(215,y+65,t('Pick ','改采 ')+NAME[1-n],8.6,COL[1-n],True)
        crop_echo(d,a['ref'][n],308,y,64,1-n)
        sq=np.square(a['pixel'][n]-a['true'][n])
        for j,x in enumerate([399,455]):
            # Identical normalization and order for both branches, both times.
            table=mpl.colors.LinearSegmentedColormap.from_list('visible_error',['#0f132f','#7c3783','#d95067','#fd994a','#fffdad'])
            for k in range(2):
                d.img(x-17+18*k,y+3,16,50,table(np.sqrt(sq[j,:,2*k:2*k+2])/.5))
            if j==1-n:d.rect(x-18.9,y+1.1,37.8,53.8,COL[j],lw=1.16)
            d.text(x,y+65,fmt_mse(sq[j].mean()),9.,COL[j] if j==1-n else INK,j==1-n)
    d.line(115,106.5,241,106.5,'#C7D2D8',.56)
    d.line(256,106.5,483,106.5,'#C7D2D8',.56)
    d.write('Fig1_zh' if cn else 'Fig1')
def fmt_mse(x):return f'{1000*x:.2f}'

def verify():
    r=data('teaserdata','teaser/ok.json')
    video=data('teaserdata','teaser/per_video.csv')
    rows=[];out=[]
    assert r['geometry']==CFG and r['target_order']==TARGET
    for key in ('val','test'):
        rs=[v for v in video if v['which']==key]
        assert len(rs)==500
        z=r['results'][key]
        for k,metric in [('prior','past'),('current','latest')]:
            assert abs(np.mean([float(rr[k]) for rr in rs])-z['means'][metric])<1.e-8
        assert abs(np.mean([int(x['switches'])/int(x['events']) for x in rs])-z['means']['switch'])<1.e-10
        a=z['paired']['past-latest']
        assert np.isclose(sum(z[k]['benefit']*z[k]['fraction'] for k in ('AB','BA')),a['delta'])
        rows.append(dict(split=key,clips=500,events=sum(int(v['events']) for v in rs),**z['means'],
                         switches=sum(int(v['switches']) for v in rs),reduction_pct=a['relative_pct'],
                         lo_pct=a['pct_ci'][0],hi_pct=a['pct_ci'][1]))
    for kind in ('contrast','pixel'):
        lock=data('teaser'+kind,'teaser/'+kind+'_lock.json')
        assert lock==r[kind]
        a=data('teaser'+kind,'teaser/'+kind+'.npz')
        assert (np.sign(lock['margins'])==[[1,-1],[-1,1]]).all()
        for k in ('pixel','ref','hist','true'):
            assert a[k].min()>=0. and a[k].max()<=1.
        assert a['pixel'].shape==(2,2,24,4)
        # Independently recover all 96 hidden values by one-dimensional interpolation.
        for i in range(2):
            y=a['ref'][i,40:64]
            np.testing.assert_allclose(y[:,TARGET],a['true'][i])
            for j,choice in enumerate(('A','B')):
                pos=sorted(CFG['S']+CFG[choice])
                v=np.stack([np.interp(TARGET,pos,row[pos]) for row in y])
                np.testing.assert_allclose(v,a['pixel'][i,j],atol=1e-6)
            if kind=='pixel':
                l=np.square(a['pixel'][i]-a['true'][i]).mean((1,2))
            else:
                l=np.square(a['contrast'][i]-a['observed'][i]).mean(1)
            out.append(dict(task=kind,split='val',video_zero_based=lock['video_index'],
                frame_one_based=lock['t'][i]+1,change=['AB','BA'][i],prediction_old=lock['margins'][i][0],
                prediction_new=lock['margins'][i][1],loss_A=float(l[0]),loss_B=float(l[1])))
    save_csv('21_teaser_cohort.csv',rows)
    save_csv('22_teaser_examples.csv',out)
    print('Verified matched frames, all 96 interpolation targets and the two 500-video summaries.')

if __name__=='__main__':
    verify()
    for cn in (False,True):render(cn)
