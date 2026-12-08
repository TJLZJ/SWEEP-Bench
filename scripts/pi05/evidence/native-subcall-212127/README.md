# SWEEP 原生渲染诊断：未复现，不代表修复

独立诊断 **212127** 已完成并通过实际产物独立审查。它不增加正式评测回合，
不改变正式路线、失败记录或预算；正式结果仍以 [230/234 单元阶段归档](../partial-230-20261208/README.md) 为准。

| 诊断臂 | 返回动作数 | 退出状态 | 墙钟时间 |
| --- | ---: | --- | ---: |
| 不插桩、固定动作回放 | 59 | 0 | 15.068 s |
| 相同回放、子调用标记 | 59 | 0 | 14.066 s |

目标是第二次正式失败 `211976_33`：seed 30028、Async E10、速度 0.125。
前 58 个动作有原始完成记录，第 59 个由最后的原始动作块重建。两臂初态和初始
RGB 精确匹配原记录，59 步动作/结果/固定相机 RGB 彼此一致，六个请求边界的
双图和重新生成的 proprio 也彼此一致。第 59 步 `success=false, done=false`，
因此这里只是 2.95 秒仿真前缀，不是一个已完成的 benchmark 回合。

**原始 RGB 只有 1 个请求已知并匹配，另外 5 个未知。** 原非初始 proprio、完整
策略历史与原 hash 顺序不可恢复。A/B 一致不代表原 59 步历史一致。两臂没有
策略模型驻留或原推理压力；使用的 GPU 为 `221aed13…`，与原失败 GPU
`e8b84509…` 不同。结论仅为本次有限覆盖的固定动作回放未复现卡顿。

标记臂的 3,698 条记录全部进入/退出配对：305 capture、610 get_picture_cuda、
610 torch、264 CPU 读回、59 step 和一次显式 reset。未触发 watchdog 或 gdb。
Slurm job/batch/extern 均正常完成，单次提交监督器正常结束，本账号活动队列为空。

## 修正过的诊断错误

首次诊断 **212084** 在两臂各 10 步后因诊断代码错误退出：冻结策略服务仅为
observation_step=0 记录图像哈希，其余请求正常返回 null；旧诊断错误地索引了
null。该错误不是原生故障复现。旧源码、审查、失败结果和独立纠错均保留在
[v1-harness-error](v1-harness-error/)，没有改标成功或删除失败。

修订版将未知保留为明确状态，并分开 A/B 相等与原始数据覆盖。真实 worker
循环的 CPU 替身测试准确复现旧错误，然后覆盖两臂完整 59 步、六个请求、
初态失败零动作、计数汇总和资源清理。31 项诊断 CPU 测试及 8 项提交保护测试
通过；测试不替代原生 GPU 故障复现。

## 证据索引

- [运行说明](RUNTIME.md) 与 [机器可读比较](runtime-summary/comparison.json)
- [实际产物独立审查](checks/runtime-review-212127.json)，SHA `d794d4485ed992d2946197d82c9fafa0f08d66a931573d07bedea73126114014`
- [准备态独立审查](code/runner-review.json)，SHA `891c563cefd5797506bc512a9a3e211cc2c8a081b5e94d9fab5893ea06ce6502`
- [固定源与输入 manifest](code/runner-manifest.json)，SHA `a52a518657be10c7ddb23c672c1254d9607d9b73e2a9aabb8dc230c6ff6ab1a1`
- [探针与 runner](code/runner.py)、[真实 worker 回归](code/test_worker_path.py)、[旧源码红测试](checks/worker-path-v1-red.log)
- [提交 intent](runtime-summary/launch-intent.json)、[真实 receipt](runtime-summary/launch-receipt.json)、[离队证明](runtime-summary/offqueue.json)
- [错误说明](CORRECTION.md)、[诊断计划和局限](PLAN.md)、[提交计划](LAUNCH_PLAN.md)

完整 38 个运行文件保留在远端及本地；本目录仅收录摘要、代码、原始小型输入
和哈希，不重复归档两臂完整 marker 日志/几何快照；原始初态输入仅保留一份供 CPU 复查。远端权威执行包仍为
`~/Projects/SWEEP-Bench/.tmp/subcall-runner-preparation-v2`，输出为：

`/shared/public/jianzhongchen/SWEEP-Bench/pi05/formal/33a4a5a33a5da343/recovery-v1/diagnostic-subcall-211976_33-v2/212127`

代码固定绑定服务器源码与输入身份，是这次诊断的审计快照，不能未经新授权
复用提交器或自动重跑。源码、依赖或路径漂移会关闭执行。若复查 CPU 测试，
应使用该服务器现有 venv、设置空 CUDA_VISIBLE_DEVICES、将 TMPDIR 限定于项目
目录，并把仓库 `scripts/pi05` 加入 PYTHONPATH；CPU 测试不会调用真实 sbatch。
