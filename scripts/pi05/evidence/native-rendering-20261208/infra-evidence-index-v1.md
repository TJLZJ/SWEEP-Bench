# SWEEP 原生异常证据清单

共7次首次恢复尝试异常：4次DeviceLost、3次watchdog；保留158个partial回合，不计正式分母。另有最初旧运行135个partial原样保留。

| Job | 节点 | 模式 / E / 速度 | seed | 背景 | 最后完成 / 出错步 | partial | 异常 |
|---|---|---|---:|---|---|---:|---|
| 194482_21 | node2 | async / 10 / 0.125 | 10036 | ['ai2thor', 2] | 103 / 104 | 36 | DeviceLost |
| 194482_32 | node3 | async / 3 / 0.125 | 30022 | ['ai2thor', 2] | 37 / 38 | 22 | watchdog |
| 194482_33 | node2 | async / 10 / 0.125 | 30022 | ['ai2thor', 2] | 61 / 62 | 22 | watchdog |
| 194482_42 | node3 | sync / 3 / 0.15 | 20021 | ['ai2thor', 8] | 88 / 89 | 21 | DeviceLost |
| 194482_73 | node3 | sync / 10 / 0.2 | 10000 | ['ai2thor', 0] | 70 / 71 | 0 | DeviceLost |
| 194482_77 | node5 | rtc / 10 / 0.2 | 10036 | ['ai2thor', 2] | 58 / 59 | 36 | watchdog |
| 194482_79 | node5 | sync / 10 / 0.2 | 20021 | ['ai2thor', 8] | 123 / 124 | 21 | DeviceLost |

完整路径、Slurm记录、GPU UUID、trace/log/裁定/堆栈SHA在[JSON索引](infra-evidence-index-v1.json)，约24KB。其SHA为`5c0ed2409bcbd654cb56fe9655e72d961efe0e4cba9d847d5490ebc367c40d3f`。

资产静态核验位于远端恢复目录`asset-static-audit-028.json`：317个GLB、5310902个浮点值，在声明的结构/有限性检查范围未发现异常。家族对照位于`background-family-controls-72.json`。两报告SHA均绑定在JSON索引内。

这些证据定位了原生渲染卡点并支持有界恢复，未证明驱动/SAPIEN根因已修复。场景家族相关性不是IID统计因果证据；不剔除AI2THOR，不按低成功率重跑。每个缺失单元仅原预算内最多两次新尝试，结果须完整50回合验收后才计入正式11700。
