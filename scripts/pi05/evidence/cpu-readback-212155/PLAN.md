# SWEEP CPU 读回候选：仅准备兼容验证

当前已获准实现独立候选模块和一次 reset 同帧兼容 runner，21 项基础与 3 项增量 CPU 测试通过，已通过独立 CPU 准备态审查。没有新 GPU 提交，没有更改正式 worker、site-packages、协议或两次恢复预算。v2 subcall 诊断未复现；是否执行候选 GPU 兼容验证仍等待根代理单独排程。

## 可检验的假设及边界

SAPIEN 3.0.3 CPU `get_picture` 与 CUDA `get_picture_cuda` 都先 `waitForRender()`。CPU 路径通过 staging buffer 下载后 map/memcpy；CUDA 路径使用可导出 GPU buffer、CUDA external memory 和 DLPack。两者仍经过 Vulkan 提交/等待，因此 CPU 路径最多绕开 external-memory/DLPack 互操作，不能声称消除已经观察到的 `vk::Device::waitForFences: ErrorDeviceLost` 或其它 GPU/driver 问题。

真实证据已有 ReplicaCAD44 的第二次 DeviceLost，不能将候选解释为 AI2THOR 专用修复。两臂都成功仅说明该次未复现。需要原路径有可重复红信号、候选无红信号且兼容门禁全部通过，才支持进一步评估；不能直接填补四个正式缺口。

## 最小候选边界

只针对当前 CPU PhysX、单环境、`sapien_cuda` 渲染的 `RenderCamera.get_picture` 分支，保持每次调用实际传入的 texture 名称顺序、batch 维度和调用次数。其它 GPU simulation/camera_group/SAPIEN 3.1 分支明确拒绝，不静默回退。

每个 texture 按 `native.get_picture(name)` → **立即生成独立拥有内存的 C 连续 NumPy 副本** → `torch.from_numpy` 保持实际 dtype → 同步复制到**原 render CUDA device** → 原 `[None, ...]` 进行。不能使用 `common.to_tensor`，它会把 uint16/uint32/float64 分别改成 int32/int64/float32。不得把 CPU physics 的 `scene.device` 当作 render device；目标绑定 `scene.backend.render_device`、Slurm 分配 GPU UUID/PCI 与 CUDA ordinal 的实测映射，并与原 CUDA tensor device 对照。不支持的 dtype 直接 fail closed，不自动 cast。

独立副本必须在下一次 native 调用前产生，避免 `mImageBuffers[name]` 复用导致悬挂 view/数据覆盖。CPU→GPU 复制使用同步生命周期（不引入 pinned memory、异步 copy 或额外流）。原 shader transforms、`sapien_env.py` 的 `torch.cuda.synchronize()`、相机 capture、renderer 更新、env.step、policy/reset/RNG/请求顺序保持原实现。候选源码和运行证据放独立目录，context manager 在 finally 恢复原 Python binding，不改安装包。

## 必须覆盖的真实相机与纹理

| 相机 | 尺寸 / shader | 实际读回纹理 |
|---|---|---|
| hand_camera | 128×128 / minimal | Color、PositionSegmentation |
| head_camera | 224×224 / default | Color、Position |
| side +y | 224×224 / default | Color、Position |
| side -y | 224×224 / default | Color、Position |
| wrist_camera | 224×224 / default | Color、Position |

精确相机 UID、shader config、texture 格式和维度以 seed30028 的真实 render identity 为准；不能只比较策略消费的两张 RGB。minimal PositionSegmentation 实际格式是 `r16g16b16a16sint`，源码注释所写 uint16 不可信。default Position 原变换是米值 float32×1000→int16，depth=-Z，必须保持其原量化、溢出和无效像素语义。

## 分层验证方案（仅第1层CPU已执行，第2层runner已准备）

1. CPU seam：通过可复用 native-buffer 假对象证明立即 copy 拥有内存；覆盖连续/非连续输入、uint8/int16/int32/uint16/uint32/float16/float32/float64 的 dtype 保持或明确拒绝、原纹理顺序、异常传播及 finally 复原。测试不得以“另写一套同逻辑”代替真实 wrapper 调用。
2. 独立同帧兼容检查：一次 capture 后对五相机全部实际纹理读取两种 transport；核原始 dtype/shape/stride/数值和非有限值位置、返回 device/batch shape、原 shader 变换后的 RGB/depth/segmentation/position。整数逐元素精确；float 首选逐元素/比特精确，若有差异先量化诊断并停止，不擅自放宽阈值。同帧双读会改变同步与墙钟，只用于语义兼容，不作为故障修复证明。
3. 独立 fresh-process 原路径与候选路径顺序 A/B：使用同 checkpoint 的原 warmup/驻留模式、同 GPU、同冻结 seed30028 初态/RGB、精确58已完成动作及重建第59步；每臂初态/实际场景/robot/object 状态 gate 在动作之前，逐步比较状态和观测。所有 subcall marker 和可能的 gdb 干预分别标识；被外部取栈干预的结果只作定位，不计自然完成。
4. 保留 20Hz、H=10、E=10、受控2步延迟和原 action schedule，新增 CPU 往返会改变 wall latency、吞吐和上下文时序，必须独立报告；不能把固定 sim 时间等同原墙钟性能或称动作/推理时序自动等价。

texture 集合的构造目前含 set；不能在候选里“顺便排序”。记录两臂真实逐调用顺序及哈希；若实验需要固定 PYTHONHASHSEED，应明示它是新诊断配置而非原正式环境。只调用原本会调用的 texture，不增加用于 device 探测的 CUDA readback。任何身份、初态、dtype/device 或观测数值不一致停止候选验证，不进入正式评测。

## 未来协议身份（若验证后获准采用）

至少显式绑定 `observation_transport`（原 cuda_external_dlpack / 候选 cpu_staging_owned_copy_to_cuda）、`copy_policy`、`dtype_policy`、`target_render_device_policy`、overlay 文件 SHA、原 `RenderCamera.get_picture`/Camera.capture/common/shader transform/BaseEnv synchronization 源码 SHA、SAPIEN/ManiSkill/torch/numpy 版本和可用 wheel/native binary 身份、renderer submodule/driver 身份、实际 camera/texture/format 配置与调用顺序策略。现有 protocol.py 不 hash site-packages，不能在旧 protocol ID 下暗中启用 overlay。

新 transport 必须产生新 protocol ID、隔离输出和新验收范围。原230完整单元及其身份永久保留；不能把4个新 transport 单元伪装成原234同协议矩阵。四缺口涉及3个 speed/seed 六条件组（v=.125/seed30000，v=.2/seed10000，v=.4/seed10000）；若以后要与旧结果联合解释，须另设计明示的版本化合同与跨 transport 配对/兼容证明，或对所需比较组整体重新验证。当前未授权任何第三次正式尝试。

## 依据

- 现装 ManiSkill `utils/structs/render_camera.py:160–181`、`utils/common.py:146–174`、`render/shaders.py:43–49` 与 `envs/sapien_env.py:621–624`。
- SAPIEN tag `731622eac5b140b320076c8a1b6eb4b553c3ccd4`，`src/sapien_renderer/camera_component.cpp:135–177`；CPU/CUDA image layout 同 format 推导，但运行时仍须逐项实测。
- svulkan2 pin `2ad24e1e96d88d3dd00fb1a7821ffcef42ab1ed9`，image download 和 queue submit/wait 共享 Vulkan fence 等待。
- 独立 reviewer 只读结论；候选现仅独立实现/CPU验证，没有 GPU 兼容结果。

## 后续范围选择的明确代价（仅评估，未获执行授权）

| 缺口所在 speed / seed-batch | 原缺失条件 | 同 seed 的最小完整比较组 |
|---|---|---|
| 0.125 / 30000–30049 | Async E3、Async E10 | Sync/Async/RTC × E3/E10，共6 cells |
| 0.200 / 10000–10049 | Sync E10 | 同上，共6 cells |
| 0.400 / 10000–10049 | RTC E10 | 同上，共6 cells |

**18 cells / 900 回合**只能形成上述三个 seed-batch 的新 transport 六条件比较。对应原有14个完整单元原样保留并明确标记旧协议，新18份也不得覆盖旧路径。这会让相关 speed 的每个 mode/E pooled 条件混合两个旧 seed-batch 与一个新 seed-batch；不能在没有额外合同与分层展示的情况下当作统一协议的 n=150 条件。

**54 cells / 2700 回合**覆盖三个 affected speeds × 三个 seed-batches × 六条件，才能使这三个速度的每个 pooled mode/E 条件各有统一新协议的150回合。对应原50个完整旧单元继续保留，选择新54作为分析版本须显式版本化，并单独列旧/新重叠结果，禁止按得分挑选。其余10个速度仍为旧 transport，因此跨全部13个速度的曲线包含协议分界，不能将全部变化归因于速度。

如果后续研究结论需要13个速度在同一 transport 下无协议分界，逻辑上需要新的完整234-cell矩阵；这不是当前建议的自动扩展，也没有获准执行。是否接受18分层结果、54三个速度统一结果或更大范围，应依据候选真实兼容和故障证据、研究问题与资源预算另定。**凑齐234不是任何一档的接受标准**；每档都须独立满足身份、配对、数值与测评验收要求，且不把当前两次预算变成隐含第三次。

源码证据限定：上述 tag/submodule 用于解释上游对应版本机制；当前安装 wheel 的原生 binary 尚未通过构建溯源或反汇编逐函数核实，不能把对应源码直接当成本机 native 栈定位证明。实际 format/dtype、设备和行为以独立运行时门禁为准。
