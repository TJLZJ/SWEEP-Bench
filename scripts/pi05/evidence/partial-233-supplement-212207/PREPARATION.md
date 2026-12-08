# 四个缺口的窄范围补充恢复约定（准备态）

根代理已明确决定将 **32、33、73、221** 的新恢复提交预算从 2 次扩大到最多 3 次：各允许一次额外的原协议整 cell（50 回合）尝试。其余单元仍最多 2 次新恢复。当前只准备代码、CPU 测试和独立审查；**没有 GPU 提交授权文件，没有提交补测**。动态 CPU 读回候选不进入此补测。

## 固定范围与保留结果

旧 `recovery-v1/plan.json`（max_new_attempts=2）、旧 state（210 routes、needs_attention）、所有失败目录和 partial-230-v1 原样保留。新目录 `recovery-v1/four-cell-supplement-v1/` 独立保存 profile、review、activation、intent/receipt、监督状态和最终结果。新 worker 仅转入原 `recovery_monitor.py → evaluate_matrix.sbatch`；原渲染、权重、seed、任务初态、动作/受控延迟、成功判定及协议 ID 均不改变。

profile 绑定：230 routes 及其 35,420 个 artifact SHA、阶段摘要/原 15 及新增 20 的验证证据、旧 plan/state、两批 receipt、四项两次失败的 trace/初态/RGB/日志/栈/退出/采样，以及原 SDK 与原生二进制/源文件身份。准备时逐个重哈 230 个完整结果的全部 artifact 和权重；提交前再核，最终再核。失败 partial 或诊断不拼接入正式分母。

| index | 条件 | 前两次新恢复 | 本补充最多 |
|---|---|---|---|
| 32 | v=.125，Async E3，seed30000–30049 | 194482_32 / 211976_32，均 native camera watchdog | 1 个新 cell |
| 33 | v=.125，Async E10，seed30000–30049 | 194482_33 / 211976_33，均 native camera watchdog | 1 个新 cell |
| 73 | v=.2，Sync E10，seed10000–10049 | 194482_73 / 211976_73，均精确 waitForFences ErrorDeviceLost | 1 个新 cell |
| 221 | v=.4，RTC E10，seed10000–10049 | 194482_221 / 211976_221，均 native camera watchdog | 1 个新 cell |

原历史阵列 `169476` 的这四项均是 **CANCELLED 0:0、Start=None、Elapsed=0**；不是一次已证明执行的评测。故补充后每项最多 3 次新恢复提交，含原取消排队项为 4 次历史提交，不能写成 4 次实际完成评测。真实全历史 477 条任务记录保留；新 4 项提交后为 481 条。旧诊断任务单列，不属于正式恢复预算。

## 一次性提交与停止语义

独立 review 通过后，还必须由根代理创建 `authorization.json`，精确绑定 profile/review/source 与动态诊断 212186 的独立验收 SHA；动态诊断通过不是自动激活。提交在 tmux 内持有旧三个 scheduler locks 和新 observer lock；live 核旧作业终态、动态终态、本账号活动队列空、原 observer paused、没有未完容量 mutation、当前分区仍 node2–5。

拟固定为一个稀疏阵列 `32,33,73,221%4`，每项 1 GPU / 8 CPU / 64G / 4h，`--partition=gpu --exclude=node2,node3 --no-requeue`，即只在 node4/5。node4 曾发生 memguard，此限制不保证节点稳定。实际提交前由根代理最终放行；当前只实现。

intent 在 `sbatch` 前持久化；任何非零、超时、模糊回执、取消或存在旧 intent 均不重提。receipt 持久化之后才释放提交临界区；worker 等待同一 receipt 并验证 array/index/no-restart 身份。SIGTERM/INT 只暂停监督，不取消已有阵列；查询临时失败仅退避。第三次失败记录 no_retry/needs_attention，不自动第四次，不取消其它仍运行的单元。完整的低成功率结果照常接受，不按 SR 决定重跑。

## 最终 234 接入与独立验收

每个新完整单元使用原 `validate_cell`（50 完整回合、154 artifact、50 段视频20Hz帧数、种子、protocol/checkpoint/trace/初态）。独立合并 **原 230 route 逐值相等 + 4 新 route**；234 个 unique resolved result paths、11700 回合。原 `aggregate(..., 50, 'formal')` 重算全部 78 个 150 回合 pooled 条件、1950 个六条件初态组及原 RGB 阈值，拒绝不同协议/权重/初态。

结果只写 supplement/final 的 routes/summary JSON+CSV/budget-history/complete 文件，status 明确为 complete_pending_independent_review；不把旧 stopped/state 伪装成功，也不创建旧 complete.json。完整披露 230 保留、四项第三次新恢复及原取消历史，原生仿真首次成功时间（成功回合条件性）与墙钟吞吐分列。最后需 reviewer 对全234 artifact/配对/统计/预算/终态再独立验收。

任何一项仍失败，保留新通过的其他整 cell；该补充无自动扩预算路径。CPU 测试只证明控制边界，不证明 native 问题修复。
