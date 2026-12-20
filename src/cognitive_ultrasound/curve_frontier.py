"""Time-quality Pareto from the native full-test table, without model calls."""
from pathlib import Path
import csv,sys
import numpy as np
from .curve_join import validate,read_json,sha256,MANIFEST,c,atomic_json

METRICS=("all_psnr","all_ssim","all_unobserved_mae")


def pareto(x,y):
    """Last axis is profile. Minimize x and maximize y, retain ties."""
    xi,xj=x[...,None,:],x[..., :,None]
    yi,yj=y[...,None,:],y[..., :,None]
    return ~((xi<=xj)&(yi>=yj)&((xi<xj)|(yi>yj))).any(axis=-1)


def summarize(rows):
    cohorts=[]
    for k,g in c.ARMS:
        a=sorted((r for r in rows if r["steps"]==k and r["dps"]==g),key=lambda r:r["case"])
        cohorts.append([[r["ms"],*(r[m] for m in METRICS)] for r in a])
    z=np.array(cohorts).transpose(1,0,2)
    n=len(z)
    if not np.isfinite(z).all() or z[:,:,0].min()<=0:raise ValueError("bad measurements")
    # One shared resampling matrix retains the time-quality and between-arm covariance.
    w=np.random.default_rng(20261126).multinomial(n,np.full(n,1/n),size=4000)/n
    draws=(w@z.reshape(n,-1)).reshape(-1,len(c.ARMS),4)
    mean=z.mean(axis=0)
    ci=np.quantile(draws,[.025,.975],axis=0)
    records=[]
    for j,m in enumerate(METRICS,1):
        sign=-1 if j==3 else 1
        frontier=pareto(mean[:,0],sign*mean[:,j])
        freq=pareto(draws[...,0],sign*draws[...,j]).mean(0)
        for i,(k,g) in enumerate(c.ARMS):
            row=dict(steps=k,dps=g,n=n,metric=m,ms=mean[i,0],ms_lo=ci[0,i,0],ms_hi=ci[1,i,0],
                     value=mean[i,j],lo=ci[0,i,j],hi=ci[1,i,j],frontier=int(frontier[i]),bootstrap_share=freq[i])
            for col,label in ((0,"ms"),(j,"quality")):
                diff=draws[:,i,col]-draws[:,0,col]
                row[label+"_vs50"]=mean[i,col]-mean[0,col]
                row[label+"_vs50_lo"],row[label+"_vs50_hi"]=np.quantile(diff,[.025,.975])
            records.append(row)
    return records


def figure(dest,records,device="NVIDIA L20"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import ScalarFormatter
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"svg.fonttype":"none",
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,3,figsize=(14,5.1))
    fig.subplots_adjust(left=.06,right=.99,bottom=.23,top=.81,wspace=.28)
    for ax,metric,title in zip(axes,METRICS,("A   PSNR (dB)","B   SSIM","C   Unmeasured MAE")):
        a=sorted([r for r in records if r["metric"]==metric],key=lambda r:r["ms"])
        front=[r for r in a if r["frontier"]]
        ax.plot([r["ms"] for r in front],[r["value"] for r in front],color="#057874",lw=1.45)
        ax.set_title(title,loc="left",weight="bold",pad=10)
        ax.set_xlabel("Steady warm frame (ms, log scale)")
        ax.set_xscale("log")
        ticks=[k for k in (2,5,10,20,30,50,75,100,150,200,300,500,800) if a[0]["ms"]*.8<k<a[-1]["ms"]*1.2]
        if len(ticks)>7:ticks=ticks[::2]
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.tick_params(axis="x",which="minor",labelbottom=False)
        ax.ticklabel_format(axis="y",useOffset=False)
        ax.grid(color="#e7ebef",lw=.65)
        for r in a:
            base=r["steps"]==r["dps"]==50
            color="#b54b23" if base else ("#057874" if r["frontier"] else "#68788c")
            x,y=r["ms"],r["value"]
            ax.errorbar(x,y,xerr=np.maximum(0,[[x-r["ms_lo"]],[r["ms_hi"]-x]]),
                        yerr=np.maximum(0,[[y-r["lo"]],[r["hi"]-y]]),
                        fmt="D" if base else "o",color=color,ms=5 if base else 4,capsize=2,lw=.85,zorder=4)
        ax.margins(x=.14,y=.15)
        if metric==METRICS[2]:ax.invert_yaxis()
        fig.canvas.draw()
        # Place labels in display coordinates. Reserve the point and its intervals first.
        taken=[]
        for r in a:
            x1,y1=ax.transData.transform((r["ms_lo"],r["lo"]))
            x2,y2=ax.transData.transform((r["ms_hi"],r["hi"]))
            taken.append((x1-4,min(y1,y2)-4,x2+4,max(y1,y2)+4))
        for r in a:
            x,y=r["ms"],r["value"]
            px,py=ax.transData.transform((x,y))
            tag=f'{r["steps"]}/{r["dps"]}'
            def cost(offset):
                u,v=offset
                a,b=px+u,py+v
                width=3.6*len(tag)
                bad=sum(l<a+width and a-width<h and bot<b+9 and b-9<top for l,bot,h,top in taken)
                edge=a-width<ax.bbox.x0 or a+width>ax.bbox.x1 or b-8<ax.bbox.y0 or b+8>ax.bbox.y1
                return 50000*edge+10000*bad+u*u+v*v
            dx,dy=min(((u,v) for u in (0,18,-18,36,-36,54,-54) for v in (16,-16,32,-32,48,-48,64,-64)),key=cost)
            taken.append((px+dx-3.6*len(tag),py+dy-8,px+dx+3.6*len(tag),py+dy+8))
            ax.annotate(tag,(x,y),xytext=(dx*72/fig.dpi,dy*72/fig.dpi),textcoords="offset points",
                        fontsize=7.5,color="#a33b16" if tag=="50/50" else "#203448",ha="center",va="center",
                        arrowprops=dict(arrowstyle="-",color="#9aa7b5",lw=.6,shrinkB=5))
    fig.suptitle("Autonomous CASL    /    500 full videos    /    "+device,y=.96,weight="bold",fontsize=13)
    fig.legend(handles=[Line2D([],[],color="#057874",marker="o",label="Non-dominated"),
                        Line2D([],[],color="#68788c",marker="o",ls="",label="Dominated"),
                        Line2D([],[],color="#b54b23",marker="D",ls="",label="Official 50/50")],
               loc="lower center",bbox_to_anchor=(.5,.07),ncol=3,frameon=False)
    fig.text(.5,.037,"Labels show warm steps / DPS calls. Bars show 95% video bootstrap intervals. Better lies toward the upper left.",ha="center")
    for ext in ("svg","pdf","png"):fig.savefig(dest/("pareto."+ext),dpi=350)
    plt.close(fig)


def main(out,p):
    rec=read_json(p/"complete.json")
    for f in ("cases.csv","source.json"):
        if sha256(p/f)!=rec["members"][f]:raise ValueError("source changed")
    source=read_json(p/"source.json")
    t=source["protocol"]
    if (t["source"]!=MANIFEST or t["split"]!="test" or len(t["lengths"])!=500 or
        sum(t["lengths"])!=88167 or t["cap"] is not None):raise ValueError("wrong scope")
    with (p/"cases.csv").open(encoding="utf-8-sig") as f:
        rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    validate(rows,t["lengths"])
    stats=summarize(rows)
    c.table(out/"pareto.csv",stats)
    figure(out,stats)
    atomic_json(out/"origin.json",dict(parent=p.name,receipt=rec,source=source))
    c.report_bundle(out,["origin.json","revision.txt","pareto.csv","pareto.pdf","pareto.png","pareto.svg"])
    atomic_json(out/"complete.json",read_json(out/"analysis_receipt.json"))
    print("PARETO_OK",len(stats),flush=True)


if __name__=="__main__":main(*map(Path,sys.argv[1:]))
