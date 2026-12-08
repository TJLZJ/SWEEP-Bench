# 候选实现状态

当前已完成一次获授权的 GPU 同帧兼容检查（212155，COMPLETED 0:0）；独立运行验收通过。未改正式代码/site-packages/结果/协议/预算。兼容 runner 只 reset seed30028 一次，在原 reset 已完成 capture 的同一帧上读取五相机十个实际纹理；不执行 env.step、策略、warmup 或额外 capture。它不构成新的正式 protocol，也不提供成功率或可靠性结论。

- `readback.py`：立即独立 NumPy C-copy，再保持 dtype 的 torch 转换与同步复制到原 render CUDA device；候选分支严格校验。原 Camera.get_obs 选择纹理和原 shader transforms 均复用；上下文 finally 复原类方法。
- `runner.py`：校验源文件/初态/RGB/SDK版本与Slurm GPU身份；原路径和候选同帧 raw 与变换后数据严格比较（shape/dtype/stride/device、非有限位置、精确字节），以及不变物理状态。初态/RGB gate 在兼容读回前；只允许隔离 diagnostic 输出。父进程有 startup1800s/stall300s/wall2100s 与已审完整进程树清理，无 gdb。
- `prepare.py`：CPU-only 绑定587份来源（原formal identity、关键SDK Python、SAPIEN主native和Pinocchio native二进制）、8份bundle和3件原始初态/RGB。它不初始化GPU、不调度。
- `test_readback.py` / `test_runner.py`：24个CPU边界测试（21基础+3增量）。CPU集成使用真实Camera.get_obs源码AST编译，不导入仿真器。覆盖 native复用buffer引起零拷贝别名的红反例、dtype、stride、非有限值、精确差异拒绝、异常复原、未知分支和纹理覆盖、初态门禁、fast-exit、嵌套setsid且忽略TERM的进程清理。

初次真实清理测试暴露新wrapper错将output Path传给clean_tree的grace参数（2个测试TypeError）。已修为clean_tree(proc, known)，精确清理那两条自有CPU测试进程后，21项Linux测试6.192秒全绿。无GPU测试或正式作业参与这次失败。

远端：`~/Projects/SWEEP-Bench/.tmp/cpu-readback-compat-v1`。CPU复验：

```sh
cd ~/Projects/SWEEP-Bench/.tmp/cpu-readback-compat-v1
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu ../../.venv/bin/python -m unittest -v test_readback test_runner
```

CPU 准备态本身不代表 GPU 执行授权。其后根代理单独授权一次检查，并独立审查 launch_once.py（10 CPU tests，launcher-review SHA dc79e9028b16300743fb01fb6fb246ff48b5b5d0c515e6759980f3edf6dbff93）。三锁、源 SHA、旧作业终态、空队列及暂停 observer 门槛通过后，通过 tmux 唯一提交 212155。run入口会要求review文件SHA绑定manifest；输出仅在独立`pi05/diagnostics/cpu-readback-compat-v1/<jobid>`。新的渲染transport如果未来用于正式评测，仍必须另建身份/协议/范围，不能拿compatibility manifest替代正式protocol。

独立审查增量：已增加faulthandler ready持久化和至多2秒落栈窗口，真实卡住CPU子进程获得非空线程栈后清理；五相机真实128/224尺寸、十纹理使用现装shaders.py AST的minimal/default transforms集成通过。另固定child共享资产/cache、项目TMPDIR、PYTHONPATH及OMP/MKL线程数，并通过真实子进程读回环境测试。旧prepared manifest/review保留为pre-review/pre-environment，不授权新manifest。当前manifest为81b30f143211a1ba602c2259b6c91a2bdfd300310c3631a4c1d6f88fc83bfe55，后续 GPU 结果见下文。

最终独立CPU readiness PASS：24项不同CPU测试独立通过；review.json SHA abe5411e0919d24bf8de0e538a7b9ee3f4482d3d1ba6b2c6bf435671f5597cb7，绑定当前manifest和runner ddc18bff4305f06d088cca19dac746224893b41092b571f3517cc755c7303834。587 source / 8 bundle / 3 original artifact SHA 均独立核验。这项 CPU 审查之后又单独完成 launcher 审查与根代理 GPU 授权。

## 单帧 GPU 结果（212155）

node5，1 GPU / 8 CPU / 64 G，45 min 限时、no-requeue；实际 12 秒，COMPLETED 0:0。监督进程完成 cleanup 后记录 worker exit 0；Slurm 终态、默认本账号活动队列为空、tmux 自然退出。没有额外提交。

| 相机 | Raw 纹理及 dtype | 原 shader 输出 | 严格比较 |
|---|---|---|---|
| hand_camera（128²） | Color:uint8；PositionSegmentation:int16 | rgb / depth / position / segmentation | 全部相等 |
| head_camera（224²） | Color、Position:float32 | rgb / depth / position | 全部相等 |
| side_camera_plus_y（224²） | Color、Position:float32 | rgb / depth / position | 全部相等 |
| side_camera_minus_y（224²） | Color、Position:float32 | rgb / depth / position | 全部相等 |
| wrist_camera（224²） | Color、Position:float32 | rgb / depth / position | 全部相等 |

10 个 raw、16 个变换后 tensor 的字节、shape/dtype/stride/device 和非有限位置均精确一致，没有放宽阈值。初态与两 RGB 原始参考完全匹配，物理状态未变；0 actions，未加载 policy。GPU UUID ff7d13ac-eefe-afd4-15c8-6c5f23c4feb9。

仅证明 seed30028 的一个 reset 帧在本次配置兼容。双读回/CPU copy 改变同步与墙钟；不证明动态帧、可靠性、策略性能或 native 故障已修复。正式结果仍为 partial 230/234，未增加任何正式尝试。

证据：本地 `runtime-212155/`；远端 `/shared/public/jianzhongchen/SWEEP-Bench/pi05/diagnostics/cpu-readback-compat-v1/`。`212155/execution-summary.json` SHA 5583a2fa01a9b62bfdf5e5563139bbea24b31017c56d366ef8d36d31ce5aa4d0；其逐项记录绑定原始比较文件和实际 Slurm 资源/终态。独立 runtime-review.json 已通过，SHA 5c1a742caa7a759a658436f4e03cb5c92442d0c846f186073a50a9211eee15f4，绑定 30 文件。独立审查重核比较记录/断言与代码身份；原始数组和物理快照未保存，不能称独立重新像素/物理回放。
