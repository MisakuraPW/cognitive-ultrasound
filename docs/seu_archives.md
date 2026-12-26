# 学校实验的归档和恢复

新提交的 field 训练、resolve、factor811、link 和 meas27 使用固定版本的源码。成功完成后，入口在作业锁仍然生效时调用 `cognitive_ultrasound.job_archive`。新实验接入时用同一入口，在所有子进程写完、汇总验收通过后调用。未结束或失败的任务保留原有文件供续跑。旧版历史启动器和并行任务共用的缓存不自动清理。

- 训练测试完成后，核对 complete.json、test.json、逐例 CSV 的 SHA-256、病例数、逐例签名以及即时和延时的病例编号。逐例 JSON 写到作业目录下的 records.zip。field_release.read 支持直接读取压缩后的 test-cases，供 field_final 和 field_factorial 使用。
- 当调用时提供了已锁定的 Git 快照、子目录及校验值，仅打包与其逐字节一致的 run 或 runtime 下的 Python 源文件。保留原始 tar、权重、配置、日志、汇总、真实数据、样例、训练断点和独立分析产物。factor811 的 gain 目录单独归档，根目录保存运行代码包。
- 发布前校验 ZIP 中每项 SHA-256，发布后再次读取并逐项对比。文件冲突时拒绝覆盖。清理中断可以用原参数重试。ARCHIVE_WARNING 表示整理未完成，先检查日志和已有 ZIP，再决定是否按原参数重试。需要保留原路径的后续任务请先恢复。
- 不要向归档器传入共享目录、Git 工作树或仍有写入者的目录。手动操作前先核对队列和输出锁。不可将归档工具用于外来不可信 ZIP。

在学校仓库根目录运行，OUT 指向具体实验目录。校验和无覆盖恢复可用以下命令。

```bash
export PYTHONPATH="$PWD/src"
py="$HOME/casl/envs/casl/bin/python"
"$py" -B -m cognitive_ultrasound.job_archive verify "$OUT"
"$py" -B -m cognitive_ultrasound.job_archive restore "$OUT"
```

接入已完成的独立作业时，单独打包逐例记录用 `pack "$OUT"`。合并归档版本快照用 `pack "$OUT" --snapshot "$archive" runtime "$sha"`。按实际验收文件选用 `--marker complete.json`、`--marker ok.json` 或 `--marker summary.json`。同一作业重试须使用相同参数。

旧批次集中归档在学校个人目录 `~/casl/archives/closed-cases-1930342-2103418/`，按其中 README.txt 的路径索引恢复。后续实验优先在本作业目录中独立归档。
