# Open-H-RF 全采心超成像

本目录只用已采集的通道信号、配对数据和固定算子。每条路径处理完整片段。原始 HDF5、旧版目标和原有校验记录只读。新结果写到学校 NVMe 的 `$HOME` 对应用户目录下的 `casl/jobs/sector29/`。

| 任务 | 输入与方法 | 主要输出 |
|---|---|---|
| tech | Technion 文件内配对 IQ，另从原始通道计算两种相位符号下的单线 DAS | native.npz、m28_phase_iq.npy、display.mp4、window.mp4、phase.mp4 |
| tue | TU/e 基波，沿每一束的中心方向做旧版单线接收，保留 640 个深度点 | native.npz、display.mp4、window.mp4 |
| zea-tech | 官方 Technion 扫描线配置 | 原生线性包络 linear.npy、实际网格 grid_m.npy、官方锚帧 official_db.npy、锁窗视频 locked.mp4 |
| zea-fund | 官方 TU/e 基波配置，声场加权联合 DAS | 同上 |
| zea-ray | 基波带通、加窗、解调、抽取、透镜参数同上，改为单方向对应本次发射 | 同上 |
| zea-harm | TU/e 另一次采集的聚焦谐波，独立重建 | 同上，不能与基波逐帧配对 |
| pair-tech | 配对 DAS、两种相位的旧单线、Zea 单线 | paired.mp4、paired.png、support.npz、done.json |
| pair-tue | 基波旧单线、Zea 联合、Zea 单线、后两者的 3 倍显示差 | 同上 |

## 怎么看结果

1. 从 Technion 的 a1、c1 第 8 帧和 TU/e 的 subject-001、002、012 开始。帧号从 0 起，a1 和 TU/e 的锚点为 0。display 依次显示旧 160 行矩形、同一数值转扇形、保留深度采样及旧灰度映射、锁定 60 dB 显示。window 和 locked 使用 40、50、60、70 dB。视频只使用原帧，20 和 33 FPS 为预览设置，无时域平滑。每个视频同时输出无损静帧。M.png 表示中心线随时间的变化。
2. 每个 Zea 任务在锚帧完整执行所列配置。official_db.npy 保留官方算子输出，official.png 统一按 −60 至 0 dB 显示。视频在包络处截取，再按整段各帧第 99.9 百分位的中位数锁定白点。原始网格上进行数值比较，扇形显示采用等物理间距双线性插值。Technion 的时间标定取自公开估计值。
3. paired 对每一段仅使用物理范围交集，取不细于最稀网格的间距。幅值做线性插值，保留每版自身白点，整段锁定。汇报未移动的线性包络相关、未经增益标定及整段拟合一次比例后的相对误差。另算浅中深与左中右九区约 ±3.5 mm 内的轴向相关峰偏移，不用它改图或改分。正值表示待比较图在更深处和参照最相似。TU/e 的系数衡量与联合重建的一致程度，不能作为准确度。改变发射权重时角网格也变了，共同网格能统一覆盖范围，不能消除所有采样差异。
4. 全部输出均以每片段 done.json 和整任务 ok.json 验收。每个 MP4 均解码检查。历史 M28 旧图复算核对的是编码前的 160 行灰度数组。脚本不根据画面亮度给心腔、心肌划区，无法从显示差直接推出组织对比度或真实分辨率提高。

## 来源与复现

- [Technion 公开参数](https://github.com/open-h/Open-H-RF/blob/main/datasets/technion/cardiac/pipeline.yaml) 与 [重建示例](https://github.com/open-h/Open-H-RF/blob/main/datasets/technion/cardiac/reconstruct.py)
- [TU/e 基波](https://github.com/open-h/Open-H-RF/blob/main/datasets/tue-cardiac/pipelines/pipeline.yaml)、[谐波](https://github.com/open-h/Open-H-RF/blob/main/datasets/tue-cardiac/pipelines/pipeline_harmonic.yaml) 与 [重建示例](https://github.com/open-h/Open-H-RF/blob/main/datasets/tue-cardiac/reconstruct.py)
- 本仓库 `meas28/acoustics.py`、`meas27/transfer_data.py` 与 `meas28/reference_movies.py`。Zea 使用学校已有 0.1.8 环境。配置来自上述公开参数，实际使用的 YAML 在每个作业目录保留。

本地运行 `PYTHONPATH=src:. python -m unittest sector.test_native`。学校在核对提交和历史后执行 `bash sector/seu.sh submit TASK REV PARTITION [尚未结束的上游作业号...]`。只有 pair 系列接受上游编号，使用 afterok 依赖。没有编号时需先核对输入的 ok.json。输出仅在学校保存。
