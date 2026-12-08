# SWEEP 新协议 v=0.4 正式验收与有限恢复

**最终独立验收 PASS：18 个完整单元、900 回合。** 六组各 150 回合，成功次数依次为 Sync E3/E10：0/0，Async E3/E10：3/0，RTC E3/E10：1/1。完整成功率、Wilson 95% CI 和成功时间见 **[RESULTS.md](RESULTS.md)**（[CSV](RESULTS.csv)）。

范围仅为新 `e57` 数值协议的 v=0.4。旧协议的 [233 个完整单元](https://github.com/TJLZJ/SWEEP-Bench/tree/ee672a302135d845bf0e6588d7be599b89895c5c/scripts/pi05/evidence/partial-233-supplement-212207) 独立保留，没有拼入本次 18 单元或分母。初次 launcher 故障、修复和 pilot 0/36 已在 [上一固定归档](https://github.com/TJLZJ/SWEEP-Bench/tree/6b2359325060db7e1aa744bb87a4cbf14241f416/scripts/pi05/evidence/launcher-and-pilot-213536) 诚实保留。

## 正式运行与恢复记录

| 事件 | 结果与处理 |
|---|---|
| 原正式数组 213952 | 16 项完整完成，共 800 回合；3、7 两项原生 CPU `get_picture` 停滞，FAILED 75:0 |
| 单元 3：Async E10，seed batch 10000 | seed 10036 卡住；此前 36 个 partial 回合全部排除，原始日志/栈/完整文件 SHA 保留 |
| 单元 7：Sync E10，seed batch 20000 | seed 20031 卡住；此前 31 个 partial 回合全部排除，原始日志/栈/完整文件 SHA 保留 |
| Slurm 记账过渡异常 | 单次查询返回 19 行，index 16 同时出现 RUNNING/PENDING；observer 严格拒绝重复项并暂停，没有重提或取消原数组 |
| 原数组稳定终态后 | 两次稳定 exact-18 查询、scope 队列为空后，使用原 receipt 执行 `follow` 封存 terminal；没有再次 `launch` |
| 独立补充约定 | 仅 `[3,7]` 各增加一次提交，总正式提交各最多 2 次；原 contract、原 claim、冻结源码与原 800 回合不改 |
| 补跑数组 214963 | 两项均 COMPLETED 0:0、各完整 50 回合；新结果路径按新 job ID 隔离，不拼接旧 partial |
| 最终验收 | 原 800 + 新 100 = 900；18 唯一结果路径、150 个六条件 seed 配对组、4500 视角比较；521 条本实验历史任务全终态并离开活动队列 |

900 回合内的 25 个合法任务 timeout 计为任务失败；两次基础设施失败的 67 个 partial 回合不进入任何成功率分母。低成功率从未触发重跑。成功时间是成功回合的首次成功步数 / 20 Hz，不是墙钟延迟。原生停滞确实发生过，补跑完成**不能证明渲染根因已经消除或长期可靠性**。

## 固定身份与验证边界

- 数值协议：`e57c7c687ae7aecf154f638d6cc76bc034036f27bb1f19153b0a91358bf0734e`。
- formal 矩阵 SHA：`3421e91459a5f01c3752fd3c11dbd6abce33e5bda4a757c018b84314d3f0c45a`。
- checkpoint：`b0cd6733571218855cd26eb16ab05668db670a17cc9a6816d7159f0ae2507c88`，训练 10000 步、选用 step 8000；H=10、20 Hz、受控延迟 2 步。
- 补充 profile SHA：`8cc5889efcb81445bcfe339a32b37a0868c5de807b570c5bd19ba0c74b241399`；补充 receipt SHA：`44485249e704988d57289390c54191326e1f09d4c498d8dd54bb68007f80299b`。
- 最终独立 review SHA：`b73c37ccceeb4bc9211da025b345d64df23b4971d989e23b389fdefa41217e21`。
- 原 13700 个文件的已验 stat/SHA 缓存匹配后复用，新增 1568 个文件 fresh hash；900 个 transport receipt、800 缓存 +100 新视频检查及严格统计/配对独立通过。没有因归档再次解码全部视频。

## 归档内容

`implementation/` 是已审恢复源码、测试、真实 Slurm fixture 和代码审查；`runtime/formal-recovery-v1/` 包含 profile、授权、唯一 intent/receipt、预算、最终严格 summary/独立 PASS 与两次新 claim。`runtime/incidents/` 保存两次 native 失败，以及 19 行记账异常和稳定终态后的同回执恢复记录。

`derived/routes-index.json` 是 18 条清晰路由索引；`derived/replacement-routes.json` 只包含两条新路由的全部 SHA。原 16 条完整路由已在 profile 中，二者可以无损重建原 canonical `final/routes.json` 并复核其 SHA，避免重复储存同一份原 800 回合 SHA 清单。`derived/episode-outcomes.json` 是从这 18 份 SHA 绑定结果提取的 900 回合轻量结局表，并非额外实验。

视频、轨迹及较大的独立 audit 保留远端原路径/SHA，见 `preparation-file-references.json`、`final-file-references.json` 和最终 review；不复制进 Git。`verify_archive.py` 只检查本归档 SHA、回执、路由重建和结果表对应关系，不运行 GPU 或重复全面评测。`ARCHIVE_MANIFEST.json` 绑定全部归档文件。

本提交只新增证据文件；运行中及已验收的远端 checkout、SDK、协议核心、launcher、原 claim 和结果没有被修改。
