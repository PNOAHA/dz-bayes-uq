# 预试网格桥接门禁偏差记录

记录日为 2026-12-26（Asia/Shanghai）。本记录在看到预试结果后、正式模拟启动前形成。项目负责人批准修正版选项 1。修订属于 **post-hoc check-logic clarification**。原协议未预先写明双缺失如何参与门禁判定，新增判据必须作为事后决定披露。

## 决定和证据边界

沿用 [DEVIATION_20261225.md](DEVIATION_20261225.md) 所记录的提速工程决定。两份记录的原件另存，本包提供脱敏副本，下表哈希对应历史原件。两棵生产树 O、SP 及其汇总、状态、封条和预试数据在本次处理期间均保持只读。未回填原门禁，未将任一原始 `bridge_pass: false` 改写为通过。正式阶段另建目录，须经两套预试全部 24,240 对块逐位核对、独立复判签封及 独立审计通过后方可部署。本文本身不证明这些步骤已经完成。

冻结协议第 49 行规定，剔除未达标拟合后，原始中央拟合仍未达标的敏感性区间缺失。第 54 行要求两网格中央及 bootstrap 对照相同。原 `summarize.py` 第 115 行同时要求区间相等和左侧非空。两个网格复用同一个原始数据中央拟合，因而该行把符合第 49 行的双空也计作不一致。原程序据此拒绝 12 组，完整保留这一结果。

## 复判规则

1. 仅比较同一预试数据集、同一权重在 full 和 weighted 下的结果（`grid=True`），且仅对 `keep=passed` 的 central 开放例外。两个区间均为 None 时，须从两套解封的 `complete.z` 分别证实唯一的 `b=-1` 块只含一个 (0,0) 拟合，该行 `retried is True`、重做 33,024 步后 `passed is False`，并保有初次与最终失败原因。同件同权重在 `keep=all` 的两个中央区间必须非空，lo、hi、width、hit、truth_below、truth_above 全等。该情景和权重的 passed 组须至少有一对非空中央区间可比。三项同时满足才记为 expected_both_missing。
2. 所有非空中央对必须六字段全等。单侧空、无证据双空、组内全空、数值不等均阻断。全留中央和两种保留策略的 bootstrap 均要求 20/20 对非空且完全相等。缺失保持 None，表内留空表示 NA，覆盖率及方法配对按有效数计算。双空不算命中，不补零，不增加分母。固定网格的敏感性比较仍为 passed 减 all，沿用旧逻辑。
3. 每个情景 × 权重 × 保留策略仍需 20 对可评的扫描与 pooled 结果。均值和扫描 SD 最大绝对差各 ≤0.005，pooled 两端和宽度各 ≤0.010。翻级、hard 且绝对误差 >0.05 的事件改变、pooled 命中改变分别最多 1/20。真实数据 45 项的两项最大差各 ≤0.005 且零翻级。未改变采样、重做、种子、网格、权重、分级、区间、估计量、科学阈值或正式推断标准。

## 观察到的影响

两份封存汇总均显示，1,440 对中有 1,407 对中央区间非空且相等，33 对双空，单侧缺失和非空值差异均为零。双空来自 11/240 件，每件涉及三个权重。情景 02、04、08、12 分别有 3、4、2、2 件，每个权重的 passed 中央区间有效数相应为 17、16、18、18，其余为 20。所有 bootstrap 对均非空且相等。以汇总表复核，原判据通过 60/72 组，按上述判据复判通过 72/72 组。各组最大绝对差的全局最大值分别为均值 0.00116404、扫描 SD 0.00090319、pooled 下端 0.00233459、上端 0.00294495、宽度 0.00254822，三类事件改变均为零。数值仅作展示，程序按未舍入值比较。

上述计数来自汇总副本，集群授权还须由原检查点独立重建，并逐字节复现原两套敏感性表。该复判只支持本设计下缩减网格的近似使用。每组 20 件不足以证明等效或覆盖校准，剔除结果仍可能受选择影响。正式模拟使用独立的 formal 键，每情景 200 个新数据集，预试和 smoke 均不并入。

正式模拟按固定块键分片。计算资源安排的变化不改变随机数键或统计规则。

## 冻结标识

| 对象 | SHA-256 |
|---|---|
| 原协议 protocol_sim_validation.md | `6576b72fb95ab8d4b5ef90b25b787e3b4f607c454b9814f3c035b65e1791e4d5` |
| O 生产签名 | `cb1b2215754457beba89d93709ab800e5126a019df415fc6b1be40824ba2a5fb` |
| SP 生产签名 | `5df220fb30d8e62bede1ee38f38ed85c75b8800287a6309ca3c5045cffd451b5` |
| O 与 SP 原 bridge.csv | `579b34806f9967683124d359b4dee864d7d33a990d4d0f7b35f63d0b65027768` |
| O 原 summary.seal | `a83c463b975d903397013d54ea2332f85dde766e1b6662fb3aeafe4c17ed39e5` |
| SP 原 summary.seal | `c98827d608ed131cbf9f05cb43716cfb06172a157fc80f8a6c76d860cf45f2ec` |
| 原 summarize.py | `5cab108ddccad538c545d47d552f69ac451ff56c84aa4abc14f5e0a0d4bec434` |
| 原 sensitivity.csv（两套相同） | `0a73b7023df2124ac7e764f52a78b9528f64719c9c15d67c8de046f5b27639c6` |
| grid45.csv | `50b23a724177594ce6e953dfeb474fbe710f7081f54ace9f7ba49dfb2b334e48` |
| DEVIATION_20261225.md 原件 | `2f6c9d3fc371a5061e7b486d4052e02be01d2c80db55b284d29aab0df6e5bf3c` |

O 为原始预试目录，SP 为提速预试目录。签名取 engine 紧凑序列化的 manifest 摘要。两份 summary.seal 的摘要包含其前置 32 字节。集群复判成功时，同目录 `SHA256SUMS_audit.txt` 登记 `fullcompare.json` 与 `bridge_audit.seal` 等文件的 SHA-256。封条绑定本文及复判程序，本文不回填这些摘要，以避免循环依赖。

## Methods

We clarified the grid-comparison rule after inspecting the pilot results and before starting the formal simulation. In the sensitivity analysis restricted to fits that passed diagnostics, both grids used the same central fit to the original data. If that fit failed again on retry, its interval remained missing on both grids. We accepted this shared absence for the grid check only after verifying the failed retry, exact agreement of the two corresponding all-fit intervals and the presence of at least one evaluable central pair in the scenario and weight group. Coverage used the number of observed intervals. All sampling procedures and numerical tolerances were unchanged.

## Supplementary information

The original implementation required a nonmissing central interval even when both grids excluded the same failed fit. It accepted 60 of 72 pilot groups. Eleven of 240 datasets accounted for 33 paired absences across three weights. Of the 1,440 pairs, the remaining 1,407 agreed on both endpoints, width, coverage and both directional miss indicators. No pair had a missing interval on only one grid. The effective central denominator ranged from 16 to 20 in the restricted analysis. All 20 bootstrap pairs per group and all 20 central pairs in the all-fit analysis had to be present and identical. The clarified rule accepted 72 of 72 groups in the archived summaries. Each group still required 20 paired estimates and pooled intervals. The absolute limits were 0.005 for the mean and scan standard deviation and 0.010 for each pooled endpoint and width. At most one pair in 20 could disagree on each of the three event indicators. This pilot provides a check of the approximation under the specified design, with limited power to assess equivalence.
