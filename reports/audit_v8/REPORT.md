# V8 审计修复报告（reports/audit_v8/）

分支 `codex/audit-v8-20261217`，基线 HEAD `f46ef6f`。任务书：`docs/V8_AUDIT_REPAIR_20261217.md`。
所有 2024 年之后的数据均为已见历史（pseudo-OOS / SEEN_HISTORY），不构成前瞻验证。

## 1. V8 代码修改正确性检查与回归测试

- `python3 -m compileall fundkit scripts`：通过。
- 全量回归 `python3 -m unittest discover -s tests -p "test_*.py" -q`：初次 353 项中 2 项失败，均为测试断言仍按 V7 语义编写，非实现错误：
  - `tests/test_final_strategy.py::test_plan_amounts`：断言 `CSI300_STRATEGY == "S2"`，但 V8 已将执行策略降级为 S0（S2 转研究态）。断言改为 `"S0"` 并注明语义。
  - `tests/test_selection_v3.py::test_tp_reentry_redeploys_proceeds`：V8 新增"卖出日禁止买入"，卖出当日的日投资额留存现金。断言改为验证现金守恒（`n_sell_days × 每日定投额`），实测 TP 卖出 1 次、现金差 10.0 元，与规则一致。
- 修复后 **353 项全部通过**。
- V8 核心修改（`fundkit/final_strategy.py`、`fundkit/timing_v3.py`）逐项核对：SL1 强制显式 RF 且拒绝无效 RF；动量改为 RF 超额口径；卖出日禁买；stop 期间暂停 release；计数按实际成交扣减；`last_mark` 持久化；结算资金到账触发 release；`combo_step` 会话序号化、拒绝 legacy 状态、严格日期递增。`data/factors/daily.csv` 的 `risk_free_daily` 在 CSI300 交易日历上 2019-01-02 起无缺失（值域 4.1e-05 ~ 1.43e-04/日）。
- 额外发现并已修复（本轮）：`scripts/final_system_backtest.py` 仍硬编码 `csi300_strategy="S2"`、计划表 role 写 `csi300_sl1_stop_S2`，与 V8 的 S0 执行决定矛盾。已改为从 `fundkit.final_strategy.CSI300_STRATEGY` 读取（当前 `"S0"`），manifest 中 SL1 标记 `RESEARCH_ONLY (V8)`。

## 2. V4 参数汇总 NaN+validated 问题

- 核对归档 `reports/selection_parameter_v4/timing/timing_parameter_summary.csv` 与原始 `timing_trials.csv`：**数值本身可复现**（同一公式重算的 dR_median/dD_median/events 与归档一致，包括 NaN），问题在有效性标记。
- 归档汇总 53 个非空单元格中 **52 个为 NaN 指标 + validated=true**。根因：V4 版 `tiers()` 的有效性门槛仅为 `events >= 3`，未检查指标有限性与 fold 覆盖；且归档 `timing_events.csv` 无 fold 列，`folds_with_events` 无法事后核算。
- 现行代码（V6 起）已改为 `events>=3 且 folds_with_events>=2 且 valid_folds>=3 且 dR_median/dD_median 有限`，并在运行时给事件标注 fold。
- 用原参数候选集合完整重跑（`scripts/timing_v4_recovery.py --out reports/audit_v8/timing`，未扩大搜索范围）：`timing_trials.csv` 9837 行（inner1-3/outer1-3）、`timing_events.csv` 61056 行（含 fold 标注）、`timing_parameter_summary.csv` 130 个具备内层事件覆盖和有限指标的单元格，0 个 NaN+事件覆盖合格。**原输出中的 `validated=true` 只是内层事件数量/窗口覆盖检查，不代表策略通过外层验证或可晋级**；V9 将该字段改名为 `event_coverage_ok`，并增加 `evidence_status=INNER_SCREEN_ONLY`。

V9 另发现并修复两项交易核算偏差：
- TP2 在一次部分卖出后会因剩余收益仍高于 g0 而立即重新武装，没有遵守“超过上轮峰值或完整的非盈利到盈利转换”条件。V8 所有 TP2 事件数、候选参数和含 TP2 回测结果撤回，必须用 V9 状态机重跑。
- timing_v3 的 SL/TP、final_strategy 的 SL1 分支原先按所有 lot 比例削减成本，而原任务书要求 FIFO。V9 已统一使用 fifo_redeem。所有依赖剩余成本/盈利门槛的 TP1、TP2 及 TP/SL 联合结果必须重跑；纯 SL1/SL2 触发规则不依赖成本基础，其价格触发和组合现金流不因 FIFO 改变，但事件 gain 记录需按 FIFO 复核。

## 3. Top1 / Top3 / Top10 选基能力：原报告比较口径撤回

`scripts/selection_v7_boards.py` 中 `RULES=list(WEIGHTS8)+["PURE_RETURN"]`；`fundkit/selection_v3.py` 的 `WEIGHTS8["EQUAL"]=(.25,.25,.25,.25)`，表示四个评分指标等权，不是同类基金全体等权持有组合。

因此，原报告将 EQUAL 描述为“同类等权基准”不准确。现有 `ranking_trials.csv` 记录的是不同评分规则各自选出的 Top-k 组合，没有显式生成同类全部合格基金等权组合或对应的指数基准组合。原报告中的 42%/53%/70% 及其“选基胜率”解释，在完成显式基准重算前撤回，不用于算法晋级或标的更换。

当前可确认的结论仅为：M0 仍是冻结的描述性排序基线；V8 没有提供足够、口径正确的证据证明 M0 Top1/Top3/Top10 相对同类全体等权基准具有稳定优势。所有历史窗口仍为 pseudo-OOS，且基金池存在幸存者偏差。后续必须单独生成 PEER_EQUAL（同类全体等权）和可获得时的 CATEGORY_INDEX 基准，再以相同形成日、持有期、交易成本和可投资基金池进行配对比较。输出仍包括 `ranking_trials.csv`、`ranking_summary.csv`、`ranking_rules.csv`、`category_top10.csv`、`fused_top10.csv`。

## 4. 同类基准对照与数据可得性核查

- 同类基准：boards 中的 EQUAL 是四个评分指标等权，不是同类全体等权组合；当前代码尚未生成 PEER_EQUAL 基准。故同类全体等权对照仍 **DATA_BLOCKED**。指数基金目前仅能以 M0 代理排名，跟踪误差/跟踪偏离需要精确基准指数数据 —— **DATA_BLOCKED**，不得声称已验证指数基金的跟踪质量。
- 历史基金池：当前目录非历史可投资全集（survivor proxy），已清退/转型基金的结果缺失 —— 标记 `SURVIVOR_PROXY_SEEN_HISTORY`。
- 份额与费用：历史代表份额按代码、当前代表份额按前端费；持续费率表缺失；历史申购限额/费率以当前快照为情景假设 —— **DATA_BLOCKED（历史真实费率/限额）**。
- 外币份额：已在 boards 按名称排除；跨币种份额的完整审计（如美元份额与人民币份额的净值口径）仍 **DATA_BLOCKED**。
- 风险匹配静态对照：`allocation/risk_matched_valuation.csv`（暴露距离约 3.7e-4，匹配为近似；报告差异而非 alpha 证明）。

## 5. 原参数候选集合重跑

见第 2 节：V3 冻结网格 + 以 inner winner 为中心的有界恢复变体，未扩大搜索范围、未预设优胜参数。各资产 inner winner 记录于 `timing/trial_manifest.json`。所有窗口为 pseudo-OOS。

## 6. 组合配置与联合回测：5% 年化 / 4% MDD 可行性

### 6.1 配置层（selection_v7_allocation，train 2024-04-15~2025-06-30 / test 2025-07-01~2026-12-11）

`allocation/target_gate_all.csv`（5325 行 = 3 池 × 1775 网格点）：

| 池 | train_eligible | historical_joint_pass | train_selected |
|---|---:|---:|---:|
| OLD7 | 1314 | 340 | 1 |
| V4NEW | 1555 | 59 | 1 |
| CURRENT_RANKED_PROXY | 1473 | 202 | 1 |

- `target_status = HISTORICAL_PROXY_PASS`（历史代理上存在通过 5%/4% 的网格点）；
- **`frozen_selection_status = NO_FEASIBLE_FROZEN_SELECTION`**：冻结的现有标的选择下 5%/4% 不可行；
- `live_status = UNVALIDATED`。train 选出的 defensive 代表在 test/full 上 TWR 降至 2.2%/3.1–5.0%，MDD 2.8%/3.5–4.2%——通过点在窗口间不稳定。

### 6.2 联合回测（joint_grid_search，641 配置 × S0–S3 × 3 窗口 = 7692 行）

- 加速引擎与完整引擎一致性验证通过（max_abs_diff ≤ 9.3e-10，`joint/consistency_check.csv`）。
- 可行性：**W1（2021-08-09 起完整窗口）0/2564 通过 5%/4% → 完整历史上 NO_FEASIBLE**；W2 364/2564、W3 412/2564 通过，但均依赖 ~2500 元/日债券的极端配置与短窗口，不具稳健性。
- 原 1500 元方案：W1 TWR 5.97%/MDD 6.26%，W2 9.25%/5.68%，W3 7.42%/5.04%——**任何窗口均不满足 4% MDD**。
- 策略比较：S1（ERP 止盈）在三个组合窗口与 S0 完全一致（0 次触发）；S2 在 W2/W3 略优于 S0（+0.07/+0.12pp TWR）、W1 略劣（-0.03pp），n_sl 12/1/1。S2 语义已变更（RF 超额动量 + 同日禁买卖），与 V7 数值不可直接比较。

### 6.3 沪深300 长历史专项（csi300_timing_backtest）

| 策略 | TWR | MDD | Sortino | 交易 |
|---|---:|---:|---:|---|
| S0 | 5.74% | 39.46% | 0.46 | UNTRIGGERED |
| S1 | 5.64% | 39.40% | 0.46 | tp=2 |
| S2 | 6.21% | 31.39% | 0.58 | sl=17 |
| S3 | 6.11% | 31.38% | 0.57 | tp=2 sl=17 |

S2 在 V8 口径下长历史仍有风险改善（MDD -8.1pp），但组合窗口内几乎不触发，且未获实盘晋升：维持研究态。

### 6.4 最终系统（final_system_backtest，修复后）

`final/final_daily_plan.csv`：1500 元/日，110020 role=`csi300_S0`；full 段 S0 TWR 5.97%/MDD 6.26%。

## 7. 总结论

1. V8 代码修改经全量回归验证正确；2 处测试断言与 1 处报告脚本硬编码已修复。
2. V4 参数汇总的 NaN+validated 缺陷已定位根因并再生干净汇总；归档 winner 的 validated 标记作废。
3. M0 评分在 Top1/Top3 无可证明的前瞻选基能力，Top10 仅弱宽度效应。
4. **5% 年化 + 4% MDD 在完整历史（2021-08 起）上 NO_FEASIBLE**；短窗口与代理池上的通过点不具备稳健性，不得据此宣称目标可达。
5. 维持 V8 决定：沪深300 执行 S0 静态定投，S2 研究态，其余资产静态定投 + 人工预警。
6. 不可修复的数据缺口（历史 PIT 基金全集、历史费率/限额、跨币种审计、真实份额结算）保持 DATA_BLOCKED 标记，未做任何提升性假设。
