# Field 训练归因，s811

A 只读既有 fresh 数据。共同预热与 B 由同一分配串接。C 在 complete.json 落盘并核验 SHA256 后从同一 latest.pt 分支。两者继承 AdamW、更新号、微批、视频排列、训练扰动和学习率。每例每 8 帧块随机抽一个有晚读的有效时刻（从物理帧 2 开始，0 起算），按有效时刻数加权训练 C。长度不足的尾块仍参与。B 和预热同步测同一诊断，不用收益训练。诊断是训练时在线采样，按抽中块平均，不能当独立测试。三轮共同预热后全自主，B、C 均固定跑至 24 轮，不以共同阶段择权。A 仍沿用原早停。A/B 同时改变早期轨迹、探索退火和自主起点，不能解读成单独的蒸馏效应。

假设学校仓库在已核实的本批提交上，执行以下命令。先看 squeue 及历史排重。第一个命令包含 risk，不再额外新投 risk。续跑将 new 换成原号，risk 和 gain 末尾均需预热号。

~~~bash
bash scripts/seu_resolve.sh submit warm-fresh-s811 gpu_4090D_low
bash scripts/seu_resolve.sh submit gain-fresh-s811 gpu_4090D_low new "$warm_id"
~~~

输出在 ~/casl/jobs/resolve/{warm,risk,gain}-fresh-s811-首个作业号。warm 和 risk 首号相同。只迁移 warm/latest.pt，正式使用各臂 locked.json 及 best.pt。部署按 protocol.json 的 mode 构造 field_model.Engine(mode)，严格加载 field_data.load(path)["net"]。用 field_test.Online 的 reset、plan、receive，私有读出不反馈。其他 field 架构可将 fresh 换成同一架构名，预热须匹配。field_resolve.Stage 仅用于训练，不增加部署参数。

每组随机删一条，原位放回或从未选位置无放回抽 3 条分别补齐。13 列只作离线共同参照。当前和晚读各按深度平均平方误差、按列求和，用参照减候选。direct 和 lag_self 为补入列，other 和 lag_other 为其他列。双时限等权，允许负收益。对组内中心化的收益乘 20，用原策略头未裁剪分数做中心化平方回归，另加 0.1 倍组均值平方抑制漂移。实际选线保留原裁剪。pair_accuracy 六对等权，平局折半，gain_per_score 为组内中心化收益对实际分数的斜率。训练阶段的年龄截断在 32，验证 age16 和 age32 为暖帧读后超阈值（含等号）的列比例。min_gap 按角度线性排列，overlap 为相邻帧重复列数。

共同阶段和两个分支分别存 history.csv、validation-best.csv、latest.pt、best.pt、protocol.json、hardware 和 calibration 记录。两臂曲线都包含共同三轮，合计 GPU 时间时只算一次。测试按 field_test 全片执行。以 test-cases 下逐例位图分析无截断覆盖。仅相同硬件、运行路径、精度可比较速度。
