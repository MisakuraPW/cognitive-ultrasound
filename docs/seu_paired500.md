# 冻结 F0 选线的 500 例 CASL 配对评测

在学校发布版执行 bash scripts/run_seu_casl.sh submit flow-student-belief-paired500 gpu-A6000。单卡，按例续算。资源时限重排复用同一作业；手动恢复仅在退出且未完成时使用同一提交，任务名追加 -resume-ID。日志依次出现 F0_VERIFIED、TEST_CASE、PILOT_INCLUDED、TEST_COMPLETE、PAIRED_500_OK。只跑这一轮，不训练、不按结果扩展。

## 锁定与来源

1937651 的 groups.test 原顺序 500 例，源 88,167 帧。每例截前 64 帧，5 例为 28/44/50/51/53 帧，不补齐，共 31,906 帧。前 8 例计入，接口和数值检查通过自动继续，不按收益过滤。该测试折曾用于历史横比，不能称为首次盲测。
复用教师归档内全部冷态（历史 cold_job 1918945 仅含部分原始文件），核对来源、真实测量与种子。冻结 A-large 1937654、FutureFlow 1958934 第 7 轮、ViViT 1870393、CASL 官方权重。四个 FM 粒子，2 次 Euler，F0 每帧选 14/112 条。仅在缓存阶段重放 FM 取得所需信念，逐例核对 1937654 的测试轨迹、动作及实测。P7 验证集轨迹不作为测试输入。旧 CASL 原生选线和旧整片汇总不混入。
原版 500 步冷帧历史计时单列。FP32 两粒子，三槽、同一随机键、第一粒子、非零实测投影，显式掩膜引导。50 步为同一 F0 采集下的官方重建器。沿用 1959483 的暖启动时间轴，450 起算，按 449 加噪，短步均匀粗积分，每步 DPS。

## 预定对照

- official 50；seq、mean、prior 各 4/8/16 步；retain、retain_flat、vivit 各 4 步。seq 不改初态，mean 与 prior 分别替换末槽深度低频为观测后和观测前均值，保留高频残差。retain 以分歧控制保留强度，retain_flat 用同一时刻同一权重图的均值。ViViT 只读取过去四帧。没有额外训练和择权。
- 各同一步数、同一读出比较 mean 与 prior 相对 seq 的差、mean 减 prior、各条件减 official，另外比较 retain 减 retain_flat。interaction 是高步数下 FM 减 seq 再减去低步数下同一差。即时、晚 1/2 帧及等等待融合各自对应相同目标。融合均匀平均同一物理时刻的各次读出。
- 同等待比较分别评第 1 至 N−1−等待帧（从 0 编号）；跨等待统一取第 1 至 N−3 帧。aligned 的 extra_fusion_vs_official 是本方法融合减即时再减去官方融合减即时。非因果晚读不能视作即时质量。

## 统计与计时

cases.csv 为每例各方法与读出，paired.csv 为病例等权配对差、2,000 次病例 bootstrap 双侧 95% 区间、胜例、平例和尾部；PSNR/SSIM 越大越好，mae 为未测区绝对误差，temporal 为帧差误差，越小越好。SSIM 另报相对 −0.002 的病例计数与区间下界，探索性多比较未校正。summary.json、report.html 与已校验的 analysis.tar.gz 保存在作业目录。
backend.csv 每条轨迹只计一次，ms 为同步暖帧到主机均摊，含初始化、ViViT 推理，不计首编译；wall_s 含该例首次编译，评分另记。timing.csv 分列 F0 动作、未来预测、历史冷帧和整例时间。预测开销只在 prior 必需。汇总前活动墙钟取自 segments，调度器终态为最后整批耗时依据。
