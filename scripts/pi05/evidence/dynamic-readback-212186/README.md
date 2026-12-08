# 59 动作动态读回兼容检查（212186）

获授权的唯一一次隔离 GPU 诊断已经完成，**独立运行验收通过**。原 CUDA 读回与 CPU 自有副本回原 CUDA 两条路径，在这一条固定动作轨迹上严格兼容。**这不是原生卡顿修复、可靠性验证或策略成功率结果。** 正式 worker、site-packages、协议、结果和尝试预算均未改变。

| 项目 | 实际核验结果 |
|---|---|
| 作业 | 212186，node5，1 GPU / 8 CPU / 64G，90 分钟上限，no-requeue；COMPLETED 0:0，实际33秒 |
| 两臂 | 各独立新进程；原 CUDA / native CPU → 立即自有 C 副本 → 保持 dtype → 原 CUDA |
| 轨迹 | seed30028、速度0.125、原 Async E10；58个原已返回动作 + 推导出的原未返回第59动作 |
| 完整记录 | 每臂60帧（初态+59步）；120个NPZ，131,499,600字节 |
| 严格比较 | 3,120个数值数组，其中1,200个五相机RGB/depth数组；60对全部 typed-state、dtype/shape/stride/device、非有限掩码与数据位严格一致 |
| 原初态 | 完整 get_state_dict 物理值及两张原PNG逐像素一致，动作前门槛通过 |
| 输入与顺序 | 59动作/结果、6次请求的A/B双图与proprio一致；五相机实际capture/texture顺序完整匹配 |
| 原请求RGB覆盖 | 只有request0可验证且匹配；request1–5为未知，不能当作原历史一致 |
| 退出 | job/batch/extern均0:0；owned队列空，监督器dead/exit0，三调度锁及单次启动锁均释放 |

独立审查重新加载了 **120个真实NPZ（allow_pickle=False）**，逐数组比对，并从保存的全部传感器RGB重建fixed composite与wrist，核对59步及6次请求的图像哈希。原始状态/数组并非只依赖运行时passed标记。13项独立CPU准备测试、10项单次提交器测试通过；所有执行源码、原始失败前缀、提交回执和402个运行/启动产物均有SHA绑定。

[最终独立运行审查](runtime-212186/runtime-review.json) · [实际两臂比较](runtime-212186/comparison.json) · [执行快照和原始产物SHA](runtime-212186/execution-summary.json) · [唯一真实提交回执](launch-v1/receipt.json) · [准备审查](review.json) · [提交器审查](launcher-review.json)

## 解释边界

- 两臂使用同一GPU7289f12d…，与原211976_33失败的物理GPU不同。原生失败这次没有复现。
- 没有策略服务器、原模型输入历史或持续GPU压力；新固定PYTHONHASHSEED=0不等于已恢复原进程的hash顺序。
- 额外完整状态/RGBD CPU复制、日志和NPZ IO改变同步时序；两臂运行耗时不能用于性能比较。
- 完整物理状态指get_state_dict公开字段，不包含隐藏solver/contact/RNG内部状态。没有新增capture、get_obs、raw纹理读回、物理步或shader变更。
- PLAN.md及manifest是冻结的准备阶段契约；本页与最终运行审查说明实际完成状态。execution-summary.json在独立审查前写入，其pending字段是当时快照，最终状态以runtime-review.json为准。

## 原始数据保留与复核

130MB级NPZ和全部逐步状态/日志**不放入Git**，完整原件保留在：

- 服务器：`/shared/public/jianzhongchen/SWEEP-Bench/pi05/diagnostics/dynamic-readback-59-v1/212186/`
- 本地：`/Users/tjlzj/Projects/Dynamic/evidence/sweep-dynamic-readback-59/runtime-212186/212186/`
- 冻结执行目录：`~/Projects/SWEEP-Bench/.tmp/dynamic-readback-59-v1/`

`execution-summary.json.runtime_artifacts_sha256`和`runtime-review.json.runtime_files_sha256`给出精确文件绑定；本地副本386个运行payload亦逐SHA验收。`archive-manifest.json`只绑定此小型Git归档，不冒充完整原始数据包。运行脚本严格绑定原路径/源码/环境，归档本身不授权额外GPU或正式补跑。
