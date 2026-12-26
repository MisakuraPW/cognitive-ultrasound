import base64,html
from .records import ROOT,FIG
CSS="""
:root{--ink:#142D47;--muted:#425F76;--blue:#1E5E9B;--green:#006E68;--rule:#CFDEE6;--bg:#E8EFF3;--warn:#AD462F}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",sans-serif;font-size:17.4px;line-height:1.55;font-variant-numeric:tabular-nums}
.page{width:1200px;height:848px;position:relative;background:#fff;margin:24px auto;padding:35px 55px 62px;break-after:page;box-shadow:0 6px 32px #173B5314}
.page:last-child{break-after:auto}
header,footer{display:flex;justify-content:space-between;align-items:center}
header{padding-bottom:12px;border-bottom:2px solid var(--ink);font-size:15px;letter-spacing:.7px;color:var(--muted)}
header b{font-weight:700;color:var(--green);letter-spacing:1.6px}
footer{position:absolute;left:55px;right:55px;bottom:23px;border-top:1px solid var(--rule);padding-top:9px;font-size:13.2px;color:#4D697E;letter-spacing:.25px}
footer b{color:var(--ink);letter-spacing:1px}
h1{font-size:36px;line-height:1.28;letter-spacing:-.4px;margin:19px 0 8px;font-weight:800}
h2{font-size:21px;line-height:1.4;margin:0 0 7px;color:var(--blue)}
p{margin:0 0 10px}
.lead{color:var(--muted);font-size:19px;margin-bottom:19px}
a{color:var(--blue);text-decoration:underline;text-decoration-color:#9EBACA;text-underline-offset:3px}
em{font-style:normal;color:var(--green);font-weight:700}
table{width:100%;font-size:16.3px;border-collapse:collapse;line-height:1.38;margin:15px 0 14px}
th,td{padding:8px 12px;text-align:right;border-bottom:1px solid var(--rule);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);background:#EDF4F7;border-top:1px solid #B5CAD6;font-size:15px}
tbody tr:last-child td{border-bottom:1px solid #AAC2CF}
td:first-child{color:#214161;font-weight:600}
td.win{background:#E8F5F3;color:var(--green);font-weight:700}
table.s{font-size:15.3px}
.s th,.s td{padding:5px 10px}
table.tight{line-height:1.29;margin:11px 0}
.tight th,.tight td{padding:2px 10px}
.tight tr:nth-child(6n+1) td{border-top:1.5px solid #8faebf}
.tight tr:nth-child(2n) td{background:#f2f7f8}
.text tbody td{text-align:left;white-space:normal}
.text thead th{text-align:left}
figure{margin:8px 0 12px}
figure img{display:block;width:100%;height:auto;object-fit:contain}
figcaption,.note{font-size:14.7px;line-height:1.6;color:#536A7D;margin:8px 0 0}
.insight{background:#ECF6F4;border-left:5px solid #0F8176;padding:12px 19px;margin-top:15px;font-size:17.5px;line-height:1.58}
.cols{display:grid;grid-template-columns:1fr 1fr;column-gap:38px;align-items:start;margin-top:19px}
.cols>section+section{padding-left:22px;border-left:1px solid var(--rule)}
.cols p{font-size:16.9px;line-height:1.65;margin-bottom:6px}
.metric{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;margin:14px 0 17px}
.metric div{border-top:3px solid var(--blue);padding:9px 0 0}
.metric div+div{border-color:var(--green)}
.metric span{display:block;font-size:15.4px;color:var(--muted)}
.metric strong{display:block;font-family:Arial,"Microsoft YaHei",sans-serif;font-size:39px;letter-spacing:-1.1px;line-height:1.28;margin:4px 0;color:var(--blue)}
.metric div+div strong{color:var(--green)}
.metric div:nth-child(3) strong{color:var(--ink)}
.rule{border-top:1px solid var(--rule);margin-top:16px;padding-top:16px}
.tag{font:600 15.5px Arial;color:var(--blue);letter-spacing:1.3px}
.warn{color:var(--warn);font-weight:700}
.math{font-family:Cambria,Georgia,"Microsoft YaHei",serif;letter-spacing:.2px;font-size:21.4px}
.echo#p6 img{max-height:218px} .echo#p8 img{max-height:171px}
.echo#p5 img{max-height:303px} .echo#p10 img{max-height:181px}
.echo#p10 .lead{font-size:17px} .echo#p10 .insight{font-size:16.8px}
#p1 .lead{font-size:18px} #p1 .note{line-height:1.48} #p1 .insight{margin-top:11px}
@page{size:1200px 848px;margin:0}
@media print{
body{background:white;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.page{margin:0;box-shadow:none}
}
@media screen and (max-width:1199px){body{padding:0}.page{margin:0 auto 20px}}
"""
def table(headers,rows,cls=''):
    t='<table class="'+cls+'"><thead><tr>'+''.join('<th>'+str(v)+'</th>' for v in headers)+'</tr></thead><tbody>'
    for row in rows:
        t+='<tr>'
        for val in row:
            v=str(val)
            t+=('<td class="win">'+v[1:] if v.startswith('!') else '<td>'+v)+'</td>'
        t+='</tr>'
    return t+'</tbody></table>'
def graphic(no,cap,height=250):
    path=next(FIG.glob(no+'_*.svg'))
    b=base64.b64encode(path.read_bytes()).decode()
    return '<figure><img style="height:'+str(height)+'px" alt="'+html.escape(cap,quote=True)+'" src="data:image/svg+xml;base64,'+b+'"><figcaption>'+cap+'</figcaption></figure>'
def insight(s):return '<div class="insight">'+s+'</div>'
def cols(a,b,c,d):
    return f'<div class="cols"><section><h2>{a}</h2><p>{b}</p></section><section><h2>{c}</h2><p>{d}</p></section></div>'
def metric(rows):
    return '<div class="metric">'+''.join(f'<div><span>{a}</span><strong>{b}</strong><span>{c}</span></div>' for a,b,c in rows)+'</div>'
def note(s):return '<p class="note">'+s+'</p>'
def doc(stem,series,pages):
    body=''
    for i,(tag,title,lead,main,foot) in enumerate(pages):
        body+=f'<article class="page" id="p{i+1}"><header><b>认知超声　 /　{series}</b><span>{tag}</span></header><main><h1>{title}</h1><p class="lead">{lead}</p>'+main+f'</main><footer><span>{foot}</span><b>{i+1:02}　/　{len(pages):02}</b></footer></article>'
    if stem.startswith('01_'):
        body=body.replace('class="page"','class="page echo"')
    script="""<script>function fit(){document.body.style.zoom=String(Math.min(1,window.innerWidth/1200))}fit();addEventListener('resize',fit);addEventListener('beforeprint',()=>{document.body.style.zoom=1});addEventListener('afterprint',fit)</script>"""
    (ROOT/(stem+'.html')).write_text('<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+series+'</title><style>'+CSS+'</style></head><body>'+body+script+'</body></html>',encoding='utf8')
    print(stem,len(pages))
