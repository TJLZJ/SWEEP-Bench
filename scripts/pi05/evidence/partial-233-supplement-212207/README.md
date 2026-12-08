# SWEEP 旧协议部分结果：233/234（补充阵列212207）

**Partial：233个完整单元、11650/11700回合；唯一缺口 index221，v=.4、RTC E10、seed10000–10049。** 旧230完整单元原样保留，补充32/33/73各50回合完成并经原验证器接受；221第三次新恢复仍native camera停滞，41个失败partial回合不入正式分母。77个条件各150回合，唯一RTC E10/v=.4条件只有100回合。

[78条件成功率与成功时间表](RESULTS.md) · [机器可读CSV](partial233/pooled-conditions.csv) · [部分验收边界与SHA](partial233/partial-stage.json)

时间是成功回合首次成功的原生仿真时间（20Hz），不是墙钟吞吐或全部回合平均。没有为了低成功率重跑、拼接失败partial、把候选读回塞入旧协议，或写full234完成/PASS。

## 本次范围与预算

独立补充profile和审查允许**仅32/33/73/221各增加一次**原协议新恢复提交：原max2不改，这四项明确最多3次新恢复，其余仍max2。原169476四项均未启动即取消；因此每项含原取消共4次历史提交，不能称4次真实评测。根代理单独激活后，tmux唯一提交212207（array%4，每项1GPU/8CPU/64G/4h、node4/5、no-requeue）；锁内核验旧230全部35420 artifact、权重和全部历史终态。

- 212207_32 / _33 / _73：COMPLETED 0:0，完整50回合，原validate_cell与154件artifact/视频帧数验收通过。
- 212207_221：FAILED 75:0，seed10041、AI2THOR6，step57完成后第58步已进入物理推进，图像读回未返回；Python native camera栈、资源、初态、trace、退出现场保留。它与前两次seed10036不同，不是确定同动作复现。
- 本实验481条历史Slurm任务全部终态，212207离队，4个调度锁释放、tmux退出。post-run回读记录非本scope账号作业212276；独立审查时还观察到212308。这些其它作业均未触碰或等待，不宣称整个账号空闲。

原始234次提交=15完成+1TIMEOUT+218取消；第一恢复219=195完成+17watchdog+7DeviceLost；第二恢复24=20完成+3watchdog+1DeviceLost；本补充4=3完成+1watchdog。共29次新恢复原生基础设施失败（21watchdog+8DeviceLost）；失败目录保留，非SR筛选。

[冻结补充约定](profile.json) · [独立代码/约定审查](review.json) · [根授权与唯一receipt](launch-212207/receipt.json) · [481终态/锁/队列回读](launch-212207/post-run-readback.json) · [第三次失败23文件证据](third-attempt-failures/212207_221.json)

## 结果验证与后续边界

侧车生成时重新核验旧230全部artifact及权重、新3完整artifact，并使用原aggregate检查全部现有初态/RGB配对、协议和checkpoint。**独立部分验收已通过（partial_verified，仍非全234完成）**：[报告](partial233/independent-review.json)，SHA a75c18d5c939be00695cb58092b3fd7cec6e8dfe026ccd85d202623196e809ec。233×154=35882 artifact；1900个完整六条件组、50个五条件组，29000对/58000视角全部实际maxdiff0，统计独立重算一致。原230及原15逐值保留；481历史任务终态，29次native失败的860个partial回合全部排除（含本轮41）。38MB原始审计清单留remote，报告绑定audit SHA cae18ddf4987642e1991619726b7af4f88bbe7291faf7294006c5c152d0e7a95。完整原routes/summary/视频/初态/trace留共享盘，本归档提供固定SHA与小型证据，不重复大raw文件。

规范远端目录：`/shared/public/jianzhongchen/SWEEP-Bench/pi05/formal/33a4a5a33a5da343/recovery-v1/four-cell-supplement-v1/partial-after-supplement-v1`。旧plan、state210、partial230以及所有尝试原目录未改；新的完整routes只在独立partial侧车中。

用户已选候选进一步验证后以**新协议完整重测v=.4三seed六条件18单元/900回合**、保留旧结果；新源码/新protocol/真实policy pilot在另一独立checkout准备，此归档没有执行新协议GPU任务，也不授权原协议第四次恢复。详见[后续范围说明](NEXT_SCOPE.md)。已有单帧/59步兼容不证明长期可靠性或native修复。

代码和[激活前历史准备说明](PREPARATION.md)保留用于审计。归档脚本绑定原共享盘路径/源SHA，不是可直接重复提交的命令；原intent存在时会拒绝再提交。
