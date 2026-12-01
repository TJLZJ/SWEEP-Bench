# SWEEP-Bench：4090-40ka 复现记录

环境配置、完整公开演示数据下载、必需仿真资产准备、单任务 ACT 训练与闭环测评均已完成。完整任务环境验证通过 **83/83**；这不代表已经训练全部80任务，也不代表复现论文性能。

## 来源与版本

- 官方仓库：https://github.com/Damin3927/SWEEP-Bench
- 上游提交：`e88094597d32fc8ff3714fc74b84c5e9d84d34ef`。
- 官方数据：https://huggingface.co/datasets/Damin3927/SWEEP-Bench
- 数据 revision：`15c180a50effe97f6a538da3e64197f936c64bab`。
- 服务器项目：`/shared/home/jianzhongchen/Projects/SWEEP-Bench`，本地分支 `jzc-dev`。未新建 GitHub fork、未向外推送。
- Python 3.12.14；PyTorch 2.11.0+cu126；ManiSkill 3.0.0b22；SAPIEN 3.0.3；NumPy 2.4.4。`uv pip check`：197个包全部兼容。
- LeRobot ACT 源码：`0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`；OpenPI client：`650c5b0283a49c42784fb5055a0507da2c6d347d`。

## 数据和资产

完整演示数据存放在 `/shared/data/SWEEP-Bench`：**16,008文件、145,361,866,607字节、16,000 episodes、1,259,153帧**；80个任务，每任务200条演示。逐文件存在性和大小与固定revision的完整官方清单一致，0缺失、0大小不符。

仿真资产存放在 `/shared/public/jianzhongchen/SWEEP-Bench/assets`。YCB、AI2THOR、RoboCasa归档已核对官方HF LFS SHA256；ReplicaCAD的872文件完整性与大小已独立核验。

| 资产 | 已完成范围 |
|---|---|
| GSO | 官方Fuel源1033/1033模型，0下载错误，固定到捕获的逐模型版本 |
| Poly Haven | 官方已发布catalog与拆分父体所需144模型、749文件；逐文件MD5与大小全部通过 |
| YCB | 470个解压文件，78个模型经官方导入流程处理 |
| ReplicaCAD | 872/872文件 |
| RoboCasa | 70,205个解压文件 |
| AI2THOR | 58,247个解压文件；归档15,610,020,413字节 |
| 桌面材质 | 39种官方材质、120张贴图，SHA256检查通过 |

最终导入manifest含2048个候选条目。官方已发布的 **1618个passing物体集合完全保持不变，1618/1618可构建，0缺失、0 pending_revet**。

## 环境与物理复核

- 按官方流程执行拆分、角色重分类与指定140个RoboCasa物体的碰撞凸包重建。
- GSO的 `collision=auto` 在未安装CoACD时采用 `convex_hull`，与官方依赖和默认导入行为一致；没有额外降低任务难度。YCB原碰撞文件及其他来源的官方处理规则得到保留。
- 完整复核169项：166通过、3维持原有拒绝（avocado_4漂移、egg_8与potato_2倾倒）。没有修改阈值、删除原passing物体或强写通过结果。
- 修复了两个上游维护流程兼容问题：pending物体阻止包初始化时的全任务注册；静止tool的检查因没有belt rider而无法取得主对象。修复仅涉及维护入口和检查器的对象引用，tool仍无rider注册、零带速，物理判据不变。正常任务代码未修改。
- 正常模式完成80动态任务各一次构建、reset、step、RGB检查，另验证ReplicaCAD、AI2THOR、RoboCasa各一个房间：**83/83通过**。没有启用维护或partial-catalog开关。
- ACT使用的4路相机均要求逐通道空间标准差>2；332个视图中的最小值为23.8949。桌面与三个房间共16张原始PNG已逐张目视核验，无空白或单色帧。
- GPU仿真入口在建场景前核对CUDA分配设备与SAPIEN的PCI地址，遵守Slurm分配。

## ACT训练与闭环测评

任务为原始 `ConveyorAxleSeat-v0`。使用全部200条演示、14,192帧；2路224×224 RGB和8维状态输入；8维关节位置及夹爪动作；ResNet18、chunk=16、执行长度=1、batch=32、seed=42，训练 **2000 steps**。训练loss由101.4400降至0.12349。

checkpoint：`/shared/public/jianzhongchen/SWEEP-Bench/act/axle-seat-v1/checkpoint-2000`。

实际重新加载checkpoint，经官方同步测评器执行；原任务物理、随机化与成功判定保持不变，采用官方table背景子集、seed=1000。

| 传送带速度 | 成功 / episodes |
|---|---:|
| 0.10 m/s | 0/3 |
| 0.25 m/s | 1/3 |
| 0.40 m/s | 0/3 |
| 总计 | **1/9（11.1%）** |

共1474次策略调用，单次平均推理约14ms。这是短训练与集成闭环验证；未完成全80任务训练、13档速度完整扫测或185背景完整性能评测，不能作为论文级复现分数。

## 可核验产物

| 作业 | 内容 | 最终状态 |
|---|---|---|
| 149942 | ACT训练 | COMPLETED，0:0 |
| 149959 | ACT测评 | COMPLETED，0:0 |
| 150151 | 169项物理复核 | COMPLETED，0:0 |
| 150170 | 83项环境验证 | COMPLETED，0:0 |

- 总审计：服务器 `/shared/public/jianzhongchen/SWEEP-Bench/installation-audit.json`；本地 `validation/installation-audit.json`，`complete=true`。
- 逐episode测评：`validation/evaluation.json`；训练记录：`validation/train_result.json`。
- 环境逐项统计：`validation/environment-smoke.json`；物理复核：`validation/revet-results.json`。
- 图片：`validation/images/`；目视核验及图片SHA256：`validation/visual-inspection.json`。
- 版本、路径、资源和复现命令详见 `CLUSTER.md` 与 `scripts/cluster_*.{py,sh,sbatch}`。训练、批量仿真和几何导入均通过Slurm执行，未修改共享site-packages。
