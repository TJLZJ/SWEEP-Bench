# 单 reset 帧 CPU 读回兼容检查（212155）

获授权的一次隔离 GPU 检查已完成，独立运行验收通过。**仅验证初始单帧兼容，不证明 native 故障修复或动态可靠性。** 正式 worker、结果、协议、重试预算均未改；正式完成度仍是 partial 230/234、11500/11700 回合，四个缺口没有新尝试。

- 作业 212155：node5，1 GPU / 8 CPU / 64G，45 分钟上限，no-requeue；实际 12 秒，COMPLETED 0:0，活动队列为空。
- 5 相机、10 raw 纹理、16 shader 后输出：字节、shape/dtype/stride/device、非有限位置均严格相等，无容差放宽。初态/RGB 门槛通过，0 actions、无模型。
- 候选：native CPU get_picture → 立即自有 C 连续副本 → 保持 dtype 的 tensor → 原 render CUDA device；保留原 shader 和同步。CPU 通路仍存在 Vulkan fence 等待，不能据此称解决 DeviceLost。
- 独立 CPU 准备审查 24 项测试；单次 durable launcher 10 项测试；运行验收绑定 30 文件。仅一个明确 receipt，未重提。

[可读结果和实现说明](IMPLEMENTATION.md) · [运行独立审查](runtime-212155/runtime-review.json) · [逐项输出与 Slurm 证据](runtime-212155/212155/execution-summary.json)

独立运行审查复核的是绑定代码的比较记录/断言；原始 tensor 和物理快照未保存，不能称独立重新像素或物理回放。原始 fixture（完整 initial-states 与两 RGB）留本地/共享盘，manifest 保留精确 SHA，本归档不重复复制。运行脚本带原环境路径/严格 SHA，不能直接在别处启动；归档本身不授权额外 GPU 或正式评测。

远端 runtime 根：`/shared/public/jianzhongchen/SWEEP-Bench/pi05/diagnostics/cpu-readback-compat-v1`；源冻结目录：`~/Projects/SWEEP-Bench/.tmp/cpu-readback-compat-v1`。旧准备态 manifest/review 原样保留作为审查历史，其通过状态不批准后续不同字节。
