# E5 新观测如何改变联合分布

本实验只估计跨视频共享的粗条件经验分布，无法识别某个患者的真实后验或证明解剖结构因果联系。运行不需要网络、权重、动作策略或教师。两路独立使用同一正式划分，按视频互斥的文件清单核验。视频身份按清单序号表示，未验证患者级去重。

## 数据和时间

- reference 的 12 个配置校验 localprobe 作业 2077401 的 ready.json 指纹、提交、清单、列顺序及分折文件哈希，复用其全帧特征。regions 的 39 个配置从同一极坐标 image 提取新特征。两路都从 train 冻结分位点、选择规则和概率表，val 只复核，写 pretest.json 后才读 test。所有配置都报告。train、val、test 分别为 6985、500、500 个视频。
- 列、深度和帧从 0 开始，深度半开区间。按 localprobe 的单位将两层均值差乘 0.5，主区域为 [40,52) 和 [52,64)。其他区域、列半径、观测与任一隐藏列的最小列距 gap 见 protocol.json。gap 减一是中间空列数。半径只对隐藏区域起作用。
- 每个视频只在 t≥2 且 t+lag<T 时形成事件，使用全部有效帧。历史为观测列 O 在 t−1 的值及相对 t−2 的变化，各按训练帧中位数分两组。O 当前读数及隐藏变量按各自训练帧三分位点分三组。等值归低组。阈值沿用 localprobe 的逐帧口径。经验概率、矩及分数按每视频每有效帧 1/(T−2−lag) 加权，条件化后各视频贡献与该事件在片内的占比成正比。配对区间先算每个视频的平均差，再等权重采样整视频 2000 次，报告均值、2.5% 与 97.5% 分位数。区间条件于冻结训练表，不覆盖训练不确定性，也没有多重检验校正。
- main0 为 O=48，A=49，B=70，main1 为 O=69，A=70，B=49。guard 改用更远的 O。same_next 与 cross_next 分别取同列、异列的下一帧 B，A 始终在当前帧。regions 在三个位置比较邻列、隔 21 列、局部连续三列及不同深度和宽度。空间距离只是几何对照。
- add_O 先读 localprobe 的 13 列，再读 O，A 和 B 保持隐藏。add_A 先读前 12 列及 O，再读 A 评估 B。前 12 或 13 列用当帧均值相对训练中位数分层，掩膜固定且与隐藏值无关。只有 add_A 的读 A 分数是预算内第 14 列的额外价值。其他读 A 分数为条件关联诊断，宽区读 A 指整个区域摘要。

## 结果字典

各配置文件夹保存 cuts.json、frozen.npz 及分折 npz。行号为 3h+j，h 为历史水平高组乘 2 加变化高组，背景高组另加 4，j 为 O 当前读数档。联合列号按 A、B、可选第三变量的三进制顺序排列。

- counts 和 weighted 为原始和视频加权联合计数，pre 和 post 为固定 h 下读 O 前后分布。moments_pre/post 依次为 A、B、A²、B²、AB 的期望及连续协方差。frames、videos、effective、per_video_mass 和 a_videos、a_frames 给出支持度。effective 为权重和平方除以权重平方和。空格填零，解读必须同时查看支持度。sample_* 是各视频首个有效事件和各格最先出现的至多三个不同视频的实测样例。
- interaction 为读 O 前后 P(AB)−P(A)P(B) 之差。ordinal_cov_change 对应档号协方差，beyond_linear 去掉唯一的档号线性协方差方向。three_way 为第三阶中心指示矩变化。tv_* 是对应张量的半 L1 范数。该分解对分档敏感。12 次同折整视频随机分半保留两半估计、方向余弦与半差噪声，后者仅为全样本波动量级估计。
- 选择规则在 protocol.json 固定。训练至少 200 个视频，复核至少 30 个，有效视频数不低于对应门槛一半，A 各档至少 20 个视频。选中格还要求两个边际 TV 均不超过 0.04，关系变化至少 0.02 且达到两倍半差噪声中位数，分半方向余弦中位数至少 0.5。replicated 另要求复核支持、方向与训练一致且通过同一边际、关系及噪声门槛。若无符合格则如实留空。
- train 表每个条件均匀加总计一个视频的伪质量，仅用于独立评分。obs_joint、obs_A、obs_B 是读 O 后的 Brier 损失降低。read_A_for_B 以相同历史和 O 下的 B 边际为参照，conditional_bits 为相应对数得分差。updated_odds 用迭代比例调整保留原有优势比并匹配新边际，对比真实新关联下读 A 后的 B 分数。odds_joint 的联合二次得分差分解为 odds_linear 和 odds_beyond 两个正交贡献，后者表示分档后超出单一双线性方向的变化。signed 贡献不是独立概率。calibration_tv 需配合 calibration_valid 使用。
- val.json、test.json 按 all、stable、supported 汇总全部、训练筛选及训练支持充分的事件。相应逐视频差值见 npz 同前缀数组，后缀 n 为有效事件数，零事件视频不纳入该子集。*_pairs.json 保留对齐视频的配置间差及区间。稳定格和多配置筛查只用于探索，不以测试结果二次选型。

独立分支 theory5-joint 的固定提交经 git archive 解包到学校 ~/casl/jobs/theory5/snapshots/提交号，校验 SHA256SUMS 后以 bash scripts/theory5.sh submit reference 或 regions 加提交号运行。日志与结果归档在 ~/casl/jobs/theory5。
