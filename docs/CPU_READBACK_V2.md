# 独立 CPU-owned 读回协议（准备中，未执行 GPU）

用户已选择验证候选后，以新协议独立重测 v=0.4 全部18单元。旧协议233个完整单元、221全部失败/partial、旧源/SDK/环境原样保留；不是旧协议第四次尝试，不把原17个v=.4结果填入新矩阵。

## 隔离与身份

- 新远端checkout：`~/Projects/SWEEP-Bench-cpu-readback-v2`；本地worktree：`~/.codex/worktrees/sweep-readback-v2/SWEEP-Bench`，branch `jzc-cpu-readback-v2`。
- 仿真解释器仍为旧SWEEP `.venv/bin/python`；模型解释器仍为ReflexBench `.pi05-venv/bin/python`，只读使用，没有安装/修改环境。独立OpenPI checkout固定原commit。
- 新 PYTHONPATH 首位指新任务/协议/策略源码，每个driver、worker、server核源码来源、entrypoint、Python前缀及包版本。运行时覆盖仅在该仿真进程的 RenderCamera 类，finally恢复，SDK文件字节不改。
- schema3 protocol涵盖新transport、保持原字节的owned-copy实现、loader/entrypoint/guard、9个SDK Python及SAPIEN native binary SHA、运行环境lock和原任务源码；policy /info、worker config与结果必须同一ID。原PID保持38b1df…。
- 不固定PYTHONHASHSEED。shell及worker Popen在解释器启动之前清除遗留值，source gate再次断言。每进程保留实际texture顺序，只记录首次primitive顺序及各camera/texture累计次数，不保留native/tensor对象，不带入诊断NPZ/typed-state逐帧采样或GDB/marker。

## 唯一必要语义变化

5个原camera、原shader/输出、原capture/get_obs调用和现有renderer同步不变。`native get_picture → 立即自有 C 连续副本 → 保持dtype → 原已核CUDA device`替代原CUDA interop读回。未知UID/texture/尺寸/backend/version拒绝，不fallback。H10、E3/10、d2、20Hz、checkpoint8000/CID b0cd6733…、全DR/185背景池、box/early_fail/终止逻辑保持原值。AST回归要求原action loop和模型Runtime（含RTC）完全相同。

## 两阶段与预算（均需另行GPU排程）

| 阶段 | 条件 | 完整scope | 每单元资源/时限 | 调度上限 | 自动重试 |
|---|---|---|---|---|---|
| 真实策略pilot | 3 modes×E{3,10}，每条件连续seed10036–10041 | 6 cells / 36回合；不计正式900 | 1GPU/8CPU/64G/90min/no-requeue | 4 | 无，每cell只允许一个claim |
| 正式新协议 | 原矩阵216–233，6条件×3 seed批10000/20000/30000，各50 | 18 cells / 900回合，同一新ID，不继承旧17 | 1GPU/8CPU/64G/4h/no-requeue | 4 | 无，每cell只允许一个claim |

pilot覆盖原两故障seed10036/10041及其间连续历史、RTC E3 prefix_end7/E10 prefix_end2、sync/async/RTC不同请求节奏。每cell一个真实持久策略服务器（原warmup与JAX路径），每回合新sim；全部回合自然终止，不能以固定58动作回放替代。pilot从10036新开server，不恢复10000–10035的原模型GPU分配历史；pilot通过不等于native原因修复或全900已通过。

合同输出：`/shared/public/jianzhongchen/SWEEP-Bench/pi05/cpu-readback-v2/contracts/{pilot,formal}.json`。新结果各在`{pilot,formal}/evaluations`，尝试/资源/watchdog在`attempts`，单次声明在`claims`。未知回执不重提；失败保留且不自动扩预算。此实现没有sbatch提交API；运行还要求明确激活文件，formal额外要求独立pilot验收绑定。

## 验收

原task SR规则与成功物理时间step/20保持；严格汇总要求六条件初态配对（原strict_scene_bounded_rgb_v2阈值不放宽）、真实policy累计计数、逐worker process/transport审计、全部视频帧/轨迹及完整cell。36和900的集合分别校验；协议/源checkout/输出root任一混用拒绝。真实模式轨迹无需相同，需比较的是相同seed的初态和原有统计。额外CPU读回会影响wall，应与原协议分别报告，不能混作同一种延迟。

已过单帧/59固定动作兼容只是候选依据。本阶段CPU测试与代码审查不能证明native可靠性；新pilot及18单元仍未运行。

调度约束：pilot/formal 均最多 4 个并发单 GPU cell，仅 node4/5。启动前只检查本 benchmark 旧作业/观察器及新 scope 无重叠；其它用户或本人其它项目作业只记录，不等待、不取消。后续提交器须持本实验相关锁并读回 Slurm 实际资源，当前未授权提交。
