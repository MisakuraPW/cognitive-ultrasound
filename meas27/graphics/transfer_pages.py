"""Produce an offline, paginated transfer report from audited group-level aggregates."""
from .transfer_tables import DOMAINS,sheet,by_group
from .layout import table,cols,metric,doc,note,insight,graphic
import numpy as np

RF_CARD='https://huggingface.co/datasets/nvidia/Open-H-RF/blob/main/technion/cardiac/README.md'
MRI_READER='https://github.com/MRIOSU/OCMR/blob/master/Python/read_ocmr.py'
MRI_CARD='https://www.ocmr.info/'
GIT='https://github.com/MisakuraPW/cognitive-ultrasound/tree/'
STEM='02_真实测量迁移基线'

def fmt(v,n=3):return f'{v:.{n}f}'
def sign(v,n=3):return f'{v:+.{n}f}'
def pct(v,n=1):return f'{v*100:.{n}f}%'
def link(h,t):return f'<a href="{h}">{t}</a>'
def diff(s,x='active_now',y='random_now',metric='psnr'):return s.diff[x,y,metric]
def change(s,x='active_now',y='random_now'):return sign(diff(s,x,y)['delta'])
def delta(s):return change(s,'active_lag','active_now')
def bid(s):return s.label+'　训练 '+s.job+'　/　逐帧核验 '+s.check
def scores(s):
    names=['随机 · 直接读出','主动 · 直接读出','随机 · 即时','主动 · 即时','随机 · 延时一帧','主动 · 延时一帧']
    rows=[]
    for k,name in zip(['random_raw','active_raw','random_now','active_now','random_lag','active_lag'],names):
        r=s.scores[k]
        rows.append([s.label if k=='random_raw' else '',name,fmt(r['psnr']),fmt(r['ssim'],4),fmt(r['mae'],5),fmt(r['nrmse'],4)])
    return rows
def story(r,m):
    body=graphic('15','左侧从上到下是每次选择，红色三角标出本次显示的时间，橙色为 MRI 的 10 条必采中心线。右侧保持测量轨迹不变，最后一列只作事后评价。',414)
    body+=cols('心超　延时有所改善，主动选择落后','6 名受试者中，主动选发射的即时 PSNR 都低于同预算随机采集，平均 '+change(r)+' dB。同一主动轨迹多等一帧，平均 '+delta(r)+' dB。参考图中的细节仍有明显损失。',
               '心脏 MRI　选择与延时均有收益','27 个文件中，主动选相位编码线的即时 PSNR 都高于同预算随机采集，平均 '+change(m)+' dB。同一主动轨迹多等一个时相，平均 '+delta(m)+' dB。')
    return ('迁移基线　/　测量与成像','同样的主动采集方法，在两个测量域得到相反的结果',
            '用真实心超通道数据和心脏 MRI 的复数测量分别训练，离线按时序回放。两行都展示测试清单第一段的中间时刻。',body,
            'Technion · a1　/　OCMR · fs_0003_1_5T_s00　　　同一模型切换主动与随机采集，按受试者或源文件等权比较')
def first(r,m):
    head='从图像域模拟走向发射选择和相位编码选择'
    lead='把无教师 TD 的信念更新和选线策略迁到两个测量域。每个域重新训练，逐帧只向模型交付主动选中的数据。'
    body=metric([('Technion · 主动相对随机',change(r)+' dB','即时 PSNR，受试者等权'),
                ('OCMR · 主动相对随机',change(m)+' dB','即时 PSNR，源文件等权'),
                ('额外等待一帧',delta(r)+' / '+delta(m),'PSNR 变化（dB） · 心超 / MRI')])
    body+=table(['测试集','测量与读出','PSNR ↑','SSIM ↑','MAE ↓','NRMSE ↓'],scores(r)+scores(m),'s tight')
    body+=note('直接读出沿用对应掩膜。心超取相干包络后插值，MRI 将未采位置置零后合并线圈。两域参考和强度标度不同，各自比较。')
    body+=insight('同一主动掩膜下，学习式即时重建比直接读出在心超上高 '+fmt(diff(r,'active_now','active_raw')['delta'])+' dB，在 MRI 上高 '+fmt(diff(m,'active_now','active_raw')['delta'])+' dB。这个差值包含时序记忆的贡献，不能用来单独评价采集策略。')
    return ('迁移基线　/　结果总览',head,lead,body,'Technion　6 人 · 25 段 · 777 帧　　　 OCMR　27 个测试文件 · 47 段 · 1,021 个时相')
def design(r,m):
    lead='延续粒子信念、学习式采集与私有重建记忆。测量域变化以后，信念跟踪的量和图像恢复方式需要一起改变。'
    body=table(['环节','Technion 心超通道数据','OCMR 动态心脏 MRI'],[
        ['动作','选择 18 / 140 个发射，每个读 64 个接收通道','每时相取 ⌈宽度 / 4⌉ 条 ky，其中中心 10 条必选'],
        ['送入模型','按单次发射计算 6 个特征，互不借用其他发射','保留所有线圈的复数测量，只沿读出轴预处理'],
        ['信念对象','单次发射内的多通道平均包络','相位编码线上各线圈读出信号的合成幅度'],
        ['重建记忆','保留曾测包络和私有图像状态','保留复数线，未刷新部分按测量年龄和分歧衰减'],
        ['全采参考','数据集提供的 DAS 包络，160 × 140','完整相位编码的线圈合成图，128 × 原 ky 宽度'],
        ['数据划分','6 折。每折 4 人训练、1 人验证、1 人测试','按视图与扫描仪分层，文件按 110 / 28 / 27 划分'],
        ['验证择权','48 轮，前 6 轮随机采集训练，后 42 轮学收益','24 轮，前 3 轮随机采集训练，后 21 轮学收益'],
    ],'text')
    body+=cols('同一条因果链','先用上一时刻信念定下整组动作，再读取本次测量。更新 4 个粒子，首帧 4 步、随后 2 步。图像读出器有独立记忆。延时支路只修正前一帧，首尾沿用即时结果。',
               '收益怎样学','训练时从当前方案移走一条非强制线，比较放回和另外三种补法。四组共用历史和噪声，按照即时图与上一帧延时图的平均误差学习打分。测试时无权查看其他补法。')
    body+=note('两套模型均从随机权重开始，不使用 CASL 教师、预训练扩散模型或 EchoNet 权重。两域均为离线逐时刻回放，尚未连接实际设备。')
    return ('迁移基线　/　共同方法','测量换了，动作和参考图怎样对应？',lead,body,
            '来源　'+link(RF_CARD,'Technion 数据卡')+'　 ·　'+link(MRI_CARD,'OCMR')+'　 ·　'+link(MRI_READER,'官方读取约定')+'　 ·　实测数据见表 12、17')
def sample(s):
    rf=s.dom=='rf'
    ex=s.example
    key=str(ex['key'])
    desc=next(r for r in s.rows if r['arm']=='active' and r['key']==key)
    n=int(desc['frames']); t=int(ex['t'])+1
    head='同一组发射，如何从通道信息恢复图像？' if rf else '相位编码线怎样随时相变化？'
    name='帧' if rf else '个时相'
    lead=f'{key}　·　第 {t} / {n} {name}。展示测试清单第一段的中间时刻，按固定位置取样，没有按效果筛选。'
    body=graphic('11' if rf else '12','上排取相同的参考强度范围 [0, 1]。下排每行是一次动作，红色三角指向展示时刻。'+('蓝色为主动发射，灰色为随机发射。' if rf else '蓝色为主动，灰色为随机，橙色为两者必选的中心线。'),373 if rf else 353)
    rx=next(i for i in s.rows if i['arm']=='random' and i['key']==key)
    body+=table(['整段均值 · PSNR','主动直接读出','主动即时','主动延时','随机即时','随机延时'],[
       ['dB',*(fmt(float(desc[k+'_psnr'])) for k in ('raw','now','lag')),*(fmt(float(rx[k+'_psnr'])) for k in ('now','lag'))]],'s')
    body+=note(('横轴为发射编号，图像保留极坐标网格。插值项没有做完整接收波束形成。' if rf else '图中的宽高比遵从评估数组，未还原毫米间距。延时对应再接收一个心动时相，无法据此推算现场等待毫秒。')+'示例用 8 位图显示，指标在量化前计算。')
    return (s.label+'　/　参考与输出',head,lead,body,bid(s)+'　 ·　数据来自公开研究集，图像只用于方法对照')
def rf_results(r):
    rows=[]
    u={k:{v['group']:v for v in arr} for k,arr in r.units.items()}
    for g,t in u['active_now'].items():
        a=t['psnr']; d=u['active_lag'][g]['psnr']; c=u['random_now'][g]['psnr']
        rows.append([g.upper(),t['series'],t['frames'],fmt(u['active_raw'][g]['psnr']),fmt(c),fmt(a),fmt(d),sign(a-c),sign(d-a)])
    mean=r.scores
    rows.append(['均值','25 段','777',*(fmt(mean[k]['psnr']) for k in ['active_raw','random_now','active_now','active_lag']),change(r),delta(r)])
    body=table(['测试人','视频','帧','插值','随机即时','主动即时','主动延时','主动 − 随机','延时 − 即时'],rows)
    body+=note('单位均为 dB。每段先平均各帧的 PSNR，再在同一人内平均所有视频，最后对 6 人等权。每名测试者对应一次独立训练，按字母顺序循环使用下一人做验证。')
    body+=cols('信念能读到什么','单个发射仅查看自己的接收数据。6 个特征包括平均包络、相干包络、中心孔径、分组孔径、相邻通道差和相干性。图像目标只在训练监督或评价时提供。',
               '结果能外推多远','6 人中，B 有 4 段、F 只有 1 段。不同折的训练人群重叠。这里列出全部测试者的差值，保留个体差异，无法据此推断新医院或新设备上的结果。')
    body+=insight('主动即时相对同掩膜相干包络插值的平均变化为 <em>'+change(r,'active_now','active_raw')+' dB</em>。这个差值包含学习式成像和时序记忆的贡献。只替换采集策略时，变化为 <em>'+change(r)+' dB</em>。')
    return ('Technion　/　逐人结果','每折留出一人，逐人看即时与延时的变化','每个时刻有 140 个候选发射，选取其中 18 个。参考来自配对的完整 DAS 图像。',body,bid(r)+'　 ·　强度按 log(1 + 幅度) / log(8193) 压缩，取前 652 个深度点后重采样至 160')
def mr_results(m):
    sel=[r for r in m.index if r['split']=='test']
    packets=[]
    src=by_group(sel,'group')
    for g,rs in src.items():
        assert len(set(r['scanner'] for r in rs))==1
        vals={k:next(r['psnr'] for r in arr if r['group']==g) for k,arr in m.units.items()}
        packets.append(dict(group=g,scanner=rs[0]['scanner'],series=len(rs),frames=sum(r['frames'] for r in rs),**vals))
    cells=[]
    for title,rs in [*by_group(packets,'scanner').items(),('全部',packets)]:
        def avg(k):return float(np.mean([r[k] for r in rs]))
        direct=avg('active_raw')
        now=avg('active_now')
        late=avg('active_lag')
        rand=avg('random_now')
        cells.append([title,len(rs),sum(r['series'] for r in rs),sum(r['frames'] for r in rs),fmt(direct),fmt(now),fmt(late),sign(now-rand),sign(late-now)])
    body=table(['扫描仪标记','文件','序列','时相','零填充','主动即时','主动延时','主动 − 随机','延时 − 即时'],cells,'s')
    body+=note('单位为 dB。31 段短轴、14 段长轴、主动脉及其他视图各 1 段。每行先在文件内平均，再对文件等权。扫描仪构成和检查视图同时变化，不能把行间差值归因于扫描仪。')
    body+=cols('保留真实测量结构','从 ISMRMRD 逐条读取和核对相位编码次数，复数平均重复测量。只在读出轴做逆变换、裁剪与重采样。每个选中的 ky 仍包含全部接收线圈。',
               '统一参考尺度','只用首时相必选中心 10 条得到的 RSS 图计算尺度，取 99.5 分位数的 1.5 倍。全测量 RSS 也除以这一尺度并裁到 [0, 1]。按序列平均，测试集 '+pct(np.mean([r['target_saturation'] for r in sel]),2)+' 的参考像素超过上限。')
    body+=insight('主动即时相对同掩膜零填充 RSS 的变化为 <em>'+change(m,'active_now','active_raw')+' dB</em>。测试文件按原始文件名分组，无法确认同一受试者是否还出现在其他文件。')
    return ('OCMR　/　逐文件汇总','27 个文件，47 段序列，1,021 个测试时相','采用有全测量参考的电影序列做回顾性回放。每时相选 28 至 52 条，包含强制中心区。',body,bid(m)+'　 ·　原始数据共 165 个文件，训练 4,193 个时相，验证 976 个时相，测试 1,021 个时相')
def deltas(r,m):
    rows=[]
    for s in [r,m]:
        for a,b,k in [('active_now','random_now','即时 · 主动减随机'),('active_lag','random_lag','延时 · 主动减随机'),('active_lag','active_now','主动 · 延时减即时')]:
            q=diff(s,a,b)
            rows.append([s.label,k,sign(q['delta']),sign(q['median']),f"{q['better']} / {q['n']}",sign(diff(s,a,b,'ssim')['delta'],4),sign(diff(s,a,b,'mae')['delta'],5)])
    body=graphic('10','横轴依次列出测试者和源文件，纵轴各自取值。蓝圆比较即时选线策略，绿菱形比较同一主动轨迹上的读出时机。',254)
    body+=table(['数据','改变项','均差 dB ↑','中位差 dB ↑','PSNR 改善','ΔSSIM ↑','ΔMAE ↓'],rows,'s')
    body+=note('同一组内先求差，再汇总。随机回放沿用已训练的同一模型和初始位置，仅替换之后的动作。预算、MRI 中心区和粒子噪声保持一致。该比较未为随机策略单独重训读出器。')
    return ('差异来源　/　配对结果','采集位置和显示时机，各改变了多少？','两组差值各有自己的参照。即时策略之间保持图像读出器相同，延时比较还保持每一帧的测量相同。',body,'来源　表 14、15　 ·　比较单位为受试者或文件。折间训练数据有重合，描述性差值不作总体显著性推断。')
def act(r,m):
    rows=[]
    for s in [r,m]:
        for arm,title in [('active','主动'),('random','随机')]:
            av=s.parts[arm][1]
            rows.append([s.label,title,pct(av['rate'],2),pct(av['overlap']),pct(av['coverage']),pct(av['free_overlap']),pct(av['free_coverage']),fmt(s.scores[arm+'_raw']['psnr'])])
    body=graphic('14','每个点对应一个受试者或源文件。向右表示相邻时刻重复率升高，向上表示全段覆盖率升高。',227)
    body+=table(['数据','动作','实采比例','总重复率','总覆盖率','可选区重复率','可选区覆盖率','直接读出 dB'],rows,'s')
    body+=cols('为什么还要看可选区','MRI 每次必收的 10 条中心线天然重叠。可选区将它们从分子、分母同时剔除。覆盖率也受片长和预算影响，需和质量分开看。','不经过学习式图像读出器','保留两套采集轨迹，直接插值或零填充。主动相比随机，心超为 '+change(r,'active_raw','random_raw')+' dB，MRI 为 '+change(m,'active_raw','random_raw')+' dB。这可以检查采集差异在另一种读出下是否还可见。')
    return ('差异来源　/　动作轨迹','有限预算集中在哪些位置？','核对每时刻的实际线数、首帧位置、强制中心线和全段覆盖。所有组按各自的测试单位等权汇总。',body,'逐帧记录经两项审计任务独立解码复核　 ·　数据见表 19、20')
def positions(r,m):
    from .positions import study
    rows=[]
    out={}
    for s in (r,m):
        z=study(s.dom)[1]
        for k,tag in [('active','主动'),('random','随机')]:
            u=z[k][1];out[s.dom,k]=u
            rows.append([s.label,tag,*(pct(u[v],2) for v in ['end_pair_rate','end_share','central_share','span8']),
                         fmt(u['gap'],1),fmt(u['longest_repeat'],1)])
    body=table(['数据','动作','两端同时选','两端占预算','中部占预算','8 帧覆盖','最大空缺','最长连选'],rows)
    body+=note('只看暖帧。两端为左右最外各一个位置，中部取图幅中心左右各 1/8。两端和中部的预算占比、8 帧滑窗覆盖、最长连选均扣除 MRI 强制中心区。最大空缺是每帧最长的连续未采位置数，再取均值。最长连选按每段的最长连续选中帧数汇总。')
    a,b,c,d=(out[v] for v in [('rf','active'),('rf','random'),('mr','active'),('mr','random')])
    body+=cols('心超　两端反复选中','主动策略有 '+pct(a['end_pair_rate'],2)+' 的暖帧同时选中两端，平均每帧最长空缺为 '+fmt(a['gap'],1)+' 个发射，随机为 '+fmt(b['gap'],1)+' 个。代码没有强制这两个位置。位置输入、卷积边界和插值规则都可能影响得分。',
               'MRI　中心附近优先','扣除 10 条必采线，主动策略仍将 '+pct(c['central_share'])+' 的自由预算放在中部，随机为 '+pct(d['central_share'])+'。即便不经学习式重建，只做零填充，主动也高出 '+fmt(diff(m,'active_raw','random_raw')['delta'])+' dB。')
    body+=insight('两域的主动策略在 8 帧内都比随机覆盖更少的位置，质量差值却方向相反。重复率本身不能判定选线好坏。下一步应区分测量位置本身的价值与随当前读数调整动作的价值。')
    body+=note('这是检查已有动作记录后追加的描述性统计。首帧、位置数量和每段原始掩膜均可独立复核。没有用它们重新选择模型或更换测试对象。')
    return ('差异来源　/　位置','去掉强制位置，主动预算集中在哪里？','逐帧解码 25 段心超和 47 段 MRI 的两套掩膜。分布统计在序列内汇总，再按受试者或源文件等权。',body,
            '来源　表 23、24　 ·　真实测量的选择记录，不推断边界偏好或中心偏好的因果机制')
def curves(r,m):
    rows=[]
    for s in (r,m):
        for f,z in s.full['folds'].items():
            rows.append([('MRI' if f=='mr' else f.upper()),'/'.join(str(z['counts'][k]) for k in ('train','val','test')),
                    '/'.join(str(z['frames'][k]) for k in ('train','val','test')),z['steps'],z['locked']['epoch'],
                    fmt(z['locked']['validation']),fmt(z['train_s']/60,2),fmt(z['val_s']/60,2)])
    body=graphic('13','浅蓝区域为随机采集训练。圆点为随机阶段结束后，验证集两种 PSNR 的平均值最高的检查点。左图字母指该折的测试者。',209)
    body+=table(['测试折','段数','帧或时相','参数更新','入选轮','验证 dB','训练 min','验证 min'],rows,'s')
    body+=note('段数和帧数均按训练 / 验证 / 测试排列。训练时保持序列顺序，每批至多 4 段，每 8 帧截断梯度。每轮覆盖训练全段并验证全段，权重锁定后才读取测试结果。实验种子为 811。')
    return ('训练记录　/　每一轮','7 份权重分别由对应的验证集选择','Technion 每折用一名验证者，验证曲线会受个体影响。OCMR 则对验证集 28 个文件等权。',body,'表 17 记录每个检查点的 SHA-256、GPU、更新数与耗时　 ·　表 18 收录全部训练曲线')
def timing(r,m):
    rows=[]; group=[]
    for s in (r,m):
        allfolds=list(s.full['folds'].values())
        z=allfolds[0];gpu=z['gpu'].replace('NVIDIA ','').replace(' 80GB HBM3','')
        assert len(set(k['gpu'] for k in allfolds))==1
        for k in ('now','lag'):
            t=s.qtime[k]
            rows.append([s.label,'即时' if k=='now' else '双输出',fmt(t['cold'],2),fmt(t['warm'],2),fmt(t['pick'],3),fmt(t['seconds'],2),fmt(t['wall_fps'],2)])
        interval=' · 3g.40gb' if s.partition=='miggpuB' and '3g.40gb' not in gpu else ''
        group.append([s.label,gpu+interval,z['amp'].upper(),f"{z['parameters']:,}",fmt(max(v['peak_gib'] for v in allfolds),2),fmt(sum(v['train_s']+v['val_s']+v['test_s'] for v in allfolds)/60,2)])
    body=table(['数据','输出','冷帧 ms','暖帧 ms','其中选线 ms','全段合计 s','FPS'],rows)
    body+=note('所有测试序列逐一计时。冷帧和暖帧分别在序列间等权，暖帧选线含噪声准备、打分和掩膜读取。FPS 用总帧数除以全段墙钟总和，含冷帧。每种宽度预热 3 帧。双输出同时保留即时结果和前一帧的修正。')
    body+=table(['任务','设备','训练混精','模型参数','峰值 GiB','训练 + 验证 + 测试 min'],group,'s')
    body+=cols('计时边界','FP32 推理，关闭 TF32。计时含掩膜应用、信念更新和图像读出。文件读入、通道特征准备、采集硬件、评分均在计时外。切片耗时不能和 EchoNet 整卡测速直接比。','证据边界','每个域只有一个训练种子，每段一个匹配的随机回放。没有现场采集、跨医院评估或临床任务标注。不同域的动作定义和测量网格不同，不作跨域速度排名。')
    src=next(iter(r.full['folds'].values()))['revision']
    body+=note('代码　'+link(GIT+src+'/meas27','训练快照 '+src[:7])+'　 ·　'+link(GIT+r.full['revision']+'/meas27','复核脚本')+'　 ·　数据　'+link(RF_CARD,'Open-H-RF Technion Cardiac，CC BY 4.0')+'　 ·　'+link(MRI_CARD,'OCMR')+'。样例为重采样和归一化后的研究图。')
    return ('时延与来源　/　单序列回放','计算耗时和等待时间分开计算','延时重建需要再接收一次测量。即便模型在数毫秒内完成计算，显示旧帧仍需等待下一个观测时刻。',body,'逐帧测试与计时见表 16、17、20　 ·　训练和复核均在东南大学智算平台执行')
def run():
    r,m=[sheet(k) for k in DOMAINS]
    doc(STEM,'跨测量迁移基线',[story(r,m),first(r,m),design(r,m),sample(r),rf_results(r),mr_results(m),sample(m),deltas(r,m),act(r,m),positions(r,m),curves(r,m),timing(r,m)])
if __name__=='__main__':run()
