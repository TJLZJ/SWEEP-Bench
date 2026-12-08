# SWEEP CPU readback v2：启动修复与 pilot 验收

**pilot 已独立验收，策略成功率为 0/36；正式 900 回合仍在运行，尚未完成。**
本目录是固定证据快照，不是正式结果或底层渲染故障已修复的证明。

| 阶段 | 作业 | 观察到的结果 | 验收范围 |
|---|---|---|---|
| launcher-v1 准备 | 无 GPU | CPU 审查 PASS | 后续实际运行暴露了测试未覆盖的解析错误；原 PASS 原样保留 |
| 首次 pilot 启动 | 212583，6 项 | 全部 FAILED 1:0，2–3 秒退出 | 资源解析器把 `AllocNode:Sid` 吞进 Partition；零 worker proof、零 core claim、零有效评测 |
| launcher-v2 修复 | 无 GPU | 真实六行 Slurm 原文回归通过，独立审查 PASS | 修复通用冒号字段名，并保留排队空节点、终态缓存清理、回执恢复检查 |
| 替代 pilot | 213536，6 项 | 全部 COMPLETED 0:0，36 回合；成功 0/36 | 747 个原物 SHA、36 视频、初态配对、传输与请求、资源、609 源码/SDK 文件独立核验通过 |
| 新协议正式测评 | 213952，18 项 / 900 回合 | 快照时 4 RUNNING、14 PENDING | 单次提交、并发 4；这里只归档启动回执，不宣称正式完成 |

## Pilot 策略结果

速度 v=0.4，H=10，seed=10036–10041，每个模式/E 条件 6 回合。表中成功次数与 Slurm 的正常退出是不同指标。

| 模式 | E | 成功 / 回合 | 成功率 | 成功回合的首次完成时间 |
|---|---:|---:|---:|---|
| Sync | 3 | 0/6 | 0% | null，无成功样本 |
| Sync | 10 | 0/6 | 0% | null，无成功样本 |
| Async | 3 | 0/6 | 0% | null，无成功样本 |
| Async | 10 | 0/6 | 0% | null，无成功样本 |
| RTC | 3 | 0/6 | 0% | null，无成功样本 |
| RTC | 10 | 0/6 | 0% | null，无成功样本 |

首次完成时间使用原生仿真步数 / 20 Hz，仅在成功回合中统计；这里不能把 null 写成 0 秒，也不能把失败终止时间或墙钟吞吐当完成时间。低成功率没有触发重试。详细表见 [PILOT_RESULTS.md](PILOT_RESULTS.md)。

## 冻结身份与预算

- 新协议：`e57c7c687ae7aecf154f638d6cc76bc034036f27bb1f19153b0a91358bf0734e`。
- checkpoint：`b0cd6733571218855cd26eb16ab05668db670a17cc9a6816d7159f0ae2507c88`，全量微调 10000 步、选用 step 8000。
- 数值核心实现固定在 [0d440c62](https://github.com/TJLZJ/SWEEP-Bench/tree/0d440c62f992fefceeeb9bb661fff447bf357ee0)。本归档没有更改该实现、SDK、运行中远端 checkout 或 launcher。
- 首次六项启动失败没有消失：每个 pilot 单元实际共有 **2 次 Slurm 提交、1 次有效 core claim / 评测**。v2 是独立 profile、独立授权和独立回执的一次零评测启动替代；不是无限重试。正式 18 项各最多一次提交。
- pilot 和正式测评使用不同阶段合同与独立授权，不自动跨阶段。两者均 1 GPU / 8 CPU / 64G，每数组并发 4，node4/5，no-requeue；pilot 90 分钟，正式 4 小时。
- 原协议 233 个完整结果及失败现场另行保留，**没有混入本目录 pilot 或新协议正式分母**。验收中引用的少量旧初态/RGB 只用于兼容性对照。

## 文件与证据链

- `implementation/launcher-v1/`：实际失败时的冻结源码与测试，SHA 对应原已通过的准备态 review。
- `runtime/launcher-v1/`：原 profile、原 PASS、首轮授权/intent/receipt、全部六份错误日志及独立零启动报告，未追改原 PASS。
- `implementation/launcher-v2/`：修复源码、27 项 CPU 测试、真实完整 Slurm fixture。
- `runtime/launcher-v2/`：修复 profile/review、零评测补充约定、pilot 完成回执/每 worker 证明，以及 formal 的不可变启动记录。
- `runtime/pilot/{review,routes,summary}.json`：实际 36 回合验收、747 个原物 SHA 引用和统计结果。正式运行结果不在这里。
- `remote-reference-manifest.json`：58 份复制原文件的绝对远端路径/SHA及正式作业当时的只读队列快照。路径中的远端原物与视频保留在共享盘；本 Git 归档不包含视频、NPZ 或大轨迹重复副本。
- `ARCHIVE_MANIFEST.json` 与 `verify_archive.py`：本地归档完整性和关键证据链的可重复检查；它不重新运行仿真或代替远端独立验收。

核心验收 SHA：pilot review `3964b85397e6b10d671da99cce422c8d597b8c890b2a76911a8df1ff213a77f5`；v2 preparation review `e0989ef8e7c6562187807d9994022d0b7607a71860d56ca6d5144815a36ccc5e`；zero-start review `bbd30cbe73a30bd96b9bc00f72b03b611571a34a6db3a6a960d1c5382d681f34`。

36 回合正常完成支持这次 pilot 的实现/资源/证据链有效，不证明长期可靠性，也不证明原 SAPIEN/Vulkan 故障根因已消除。CPU owned-copy 仍可能共享 Vulkan fence 等待；正式结果须待独立验收。
