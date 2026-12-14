# Selection V4 报告：标的选择、资产配置与交易参数优化（修正版）

- 代码基线：V3 `17e8682` + V4 P0 修复（`29e7287` 起）
- 数据截止：净值 2026-12-11；因子 2026-12-11（本轮补齐）；渠道快照 2026-12-14（东财，静态情景）
- 性质声明：所有窗口均为 pseudo-OOS（2024–2026 历史在 V3 已被查看）；历史动态选基验证仍为 SURVIVOR_PROXY（目录为幸存者快照）；**本轮不执行任何真实交易**。
- 与 V3 的制度差异：5% 收益 / 4% 回撤从硬验收降级为参考评价基准（任务书 §二），不再输出 NO_FEASIBLE 终止。

## 1. P0 修复（详见 bug_fix_audit.md）

| Bug | 影响 | 修复 |
|---|---|---|
| feasible 只判 MDD 未含 TWR | defensive 135 条"可行"中 129 条 TWR<5% | 改为 return/drawdown/joint/data/execution 五个分类字段 |
| bfill 未来净值回填 | 本组结果差 ≤0.007pp，但属泄漏隐患 | timing_v3 支持 NaN（不成交、留现金），final 传原始价格 |
| 因子日历止 12-04 与报告 12-11 矛盾 | 实际回测短 5 个交易日 | daily.csv 补齐至 12-11，重跑 final 窗口对齐 |
| 报告称最后一折满足 5% 与其为负矛盾 | 错误陈述 | 删除该结论，如实报告 |
| 引擎一致性 | — | R0 双引擎数值一致（差异 2e-16，见 joint/engine_consistency_check.csv） |

全套 307 项回归测试通过（含新增 4 项 NaN/再入场测试）。

## 2. 标的选择（P1）

四期限榜单直接复用 V3 冻结的 2026-12-11 榜（M0_v2 + FUSION_EQ；24 组权重实验在 V3 无稳定增益，本轮不重跑）。共识选择结果与 V3 完全一致：

| 袖珍 | 入选 | 关键证据（1y/3y 收益，回撤） |
|---|---|---|
| 短期政金债 | 008844 | 3.6%/3.1%，D3y 0.70%；OPEN 无限额（009615 为 3.2%/2.4%，D3y 0.39%） |
| 短债 | 003078 | 2.4%/2.6%；OPEN（016662 为 LIMITED 日限 5 万） |
| 主动纯债 | 460008 | 5.3%/3.5%，S=0.856（002175 仅 2.9%/4.7%，S=0.749） |
| 主动权益 | 002849/002597/003026/004496 | 共识 S 前四 + 公司去重 + 风格≥2 + 1y 相关≤0.85 |

**重要发现（规则缺陷）**：`name[:2]` 公司去重把 001069（华泰柏瑞消费成长）误判为与 460008（华泰柏瑞稳健收益）同系而排除；其 3 年收益 28.4% 为主动候选中最高。该缺陷如实记录，未在本轮改规则（属算法变更，需独立验证）。

比较表：`fund_selection_comparison.csv`（含 OLD7/V3NEW/各类别 TOP10 候选的四期限 R/D/L/M/A、限额、费率）；`selected_funds.csv`。

## 3. 资产配置（P2，3,780 组试验）

`allocation/allocation_trials.csv`；`allocation/risk_budget_summary.csv`。

### 风险预算前沿（外层验证 2023-10→2026-10，sleeve-only，B=1500）

| 预算 | OLD7 TWR/MDD | V4NEW TWR/MDD |
|---|---|---|
| 2% | 6.41% / 1.58% | 6.24% / 1.66% |
| 3% | 9.05% / 2.70% | 8.16% / 2.90% |
| ≥4% | 10.37% / 3.33% | 8.16% / 2.90% |

四个必答问题：
1. **4%→5%/6%**：无收益增益——无约束最优（e=0.30,d=0.15）sleeve MDD 仅 2.9–3.3%，预算不约束。
2. **4%→3%**：OLD7 损失 1.32pp（10.37→9.05）；**→2%**：OLD7 损失 3.97pp，V4NEW 损失 1.91pp。
3. **新旧标的**：相同配置下 **OLD7 回放优于 V4NEW**——外层 sleeve 平均 +1.25pp（胜率 89%），近期完整窗口 +1.41pp（胜率 90%），MDD 高 0.2–0.4pp。即 V3 评分换仓在历史回放中为负贡献（pseudo-OOS，且评分本身用到了 2026 年数据，存在回看偏差；如实双向呈现）。
4. **B 的风险效应**：含 305 固定组时，B=1000→2000 使 TWR 降 ~1.3pp、MDD 降 ~2.2pp（固定组权益/QDII 占比从 30.5% 摊薄到 15.3%）——风险差异主要来自固定组占比的机械变化，不是择时。

近期完整窗口（含 305 组，2024-04→2026-12）4% 预算内最优：OLD7 6.59%/3.66%，V4NEW 6.72%/3.94%。

## 4. 止盈止损（P3，664 组试验 × 12 资产）

`timing/timing_trials.csv`、`timing/timing_parameter_summary.csv`（每资产每族收益增强/均衡 0/25/50/100bp/防御三档）、`timing/trial_manifest.json`（H1–H4 事前登记）。

单资产配对差（ΔR=策略-基准，ΔD=基准-策略，中位数）：

| 资产/族 | 内层 ΔR/ΔD | 外层 ΔR/ΔD | 解读 |
|---|---|---|---|
| csi300 SL1 优胜 | +10.5pp / +14.7pp | **-12.7pp / +11.2pp** | 熊市保护真实，但恢复过慢（r=3 且需站上 MA252）错失 2024-09 反弹 |
| csi300 SL1 +恢复变体(r=1,f=.25,再入场20d) | +3.1pp / +5.4pp | **≈0 / +2.5pp** | H1 证实：快速恢复+再入场消除了收益牺牲，保留部分回撤改善 |
| csi300 TP2vol 优胜 | +7.3pp / +11.5pp | -8.5pp / +7.4pp | 同上结构 |
| csi300 TP +止盈再入场 | ≈0 / ≈0 | ≈0 / ≈0 | H4 证实：再入场使止盈净效应归零（对称结果） |
| 主动权益/债券/黄金/QDII | 多数无优胜或效应≈0 | — | 证据不足，标 UNVALIDATED |

结论：**V3 "止盈止损全拒"的主因是恢复机制过慢而非风险识别错误**；但修复后在组合层面的净效应仍≈0（见下节），故默认不启用，保留 csi300 止损作防御型可选。

## 5. 动态定投（P4）

`dynamic/dynamic_trials.csv`。模型消融（B=1500, e=.10, d=.10）：

| 模型 | 近期窗口 TWR（λ=.25） | vs 静态 |
|---|---|---|
| static | 5.94% | — |
| V（估值） | **6.48%** | +0.54pp |
| M（趋势） | 6.05% | +0.11pp |
| V+M | 6.19% | +0.25pp |
| V+M+E | 6.04% | +0.10pp |

**估值（yield/erp）是唯一稳定贡献因子**；E 因子无增益（不纳入）。λ=0.5 收益更高（7.54%）但 MDD 升 0.3pp；λ=0.25 与静态 MDD 持平 → 选 λ=0.25。组合风控 old/target 阈值在本窗口未触发，无增量（如实记录）。

## 6. 联合回测（P5：4 配置 × 8 策略 × 8 固定窗口 + 9 滚动窗口）

`joint/joint_strategy_comparison.csv`、`rolling_window_results.csv`、`joint/timing_events.csv`。

全窗口（2024-04-15→2026-12-11，连续，TWR/MDD）：

| 配置 | R0 静态 | R1 动态 | R4 静态+止盈止损 | R7 动态+止盈止损 |
|---|---|---|---|---|
| OLD7 均衡 | **12.55% / 5.69%** | **13.75% / 5.52%** | 12.36% / 5.66% | 12.94% / 5.50% |
| OLD7 低回撤 | 8.45% / 4.56% | 9.42% / 4.44% | 8.36% / 4.58% | 8.73% / 4.46% |
| V4NEW 均衡 | 9.42% / 5.69% | 10.31% / 5.68% | 9.40% / 5.70% | 9.69% / 5.68% |
| V4NEW 低回撤 | 7.71% / 4.96% | 8.51% / 4.95% | 7.70% / 4.98% | 7.91% / 4.97% |

滚动 6 个月窗口（步长 3 个月，9 窗）：**R1-R0 在 4 配置 × 9 窗 = 36/36 全部为正**（均值 +1.1pp~+2.1pp 年化）——动态定投是本轮最稳健的增益来源。择时叠加（R7-R1）在组合层面为 -0.1~-0.8pp，净效应为负或≈0。

分年度（R0→R1，OLD7 均衡）：2024 部分年 16.4%→19.4%；2025 18.7%→21.0%；2026 以来 2.0%→2.4%（债市调整+权益震荡，所有组合近 6 个月收益 ≈0 或微负）。

## 7. 最终方案（B=1500 参考；`final_daily_plan.csv`、`final_strategy_params.json`）

三套方案均保留 305 元固定组原金额（参与动态/择时研究但不改正常定投）：

- **低回撤**：e=0.15–0.20、d=0.15（外层 MDD 1.6%，全窗口 MDD 4.4–5.0%）
- **均衡**：e=0.30、d=0.15（外层 MDD 2.9–3.3%，全窗口 MDD 5.5–5.7%）
- **高收益**：与均衡相同——前沿在 3% 预算后走平，无更高收益的可行配置（B=1500）。
- 其他预算：B=1000–2000 的前沿见 `risk_budget_summary.csv`；B 越小 305 固定组占比越高、波动越大。
- 动态：V 模型 λ=0.25，仅作用于新增资金。
- 择时：默认不启用（R1）；防御需求可启用 csi300 止损变体（SL1 H252 c1 f0.25 r1 + 20 日再入场）。

## 8. 总体结论（任务书 §9.5 十问）

1. **换基证据不足**：评分共识支持 V4NEW，但历史回放 OLD7 全面占优（+1.3pp 左右）。001069 被公司去重规则误排是部分原因。两版方案并呈，实盘切换需自行决断。
2. **配置**：e=0.30、d=0.15、政金：短债 1:1–3:1 差异微小；无约束最优已在 4% 预算内（sleeve 口径）。
3. **风险预算收益水平**（外层验证，sleeve）：2%→6.2–6.4%；3%→8.2–9.1%；≥4%→8.2–10.4%。
4. **止盈**：单资产熊市保护真实，但再入场后净效应≈0；组合层面无增益。
5. **止损**：V3 的失败主因是恢复过慢；修复后单资产外层 ΔR≈0、ΔD+2.5~4.7pp（csi300）。
6. 适合止损的仅 csi300（及主动权益弱证据）；黄金/QDII/债券均无验证增益。
7. 参数见 `final_strategy_params.json`；无证据类别保持 UNVALIDATED。
8. **动态定投优于静态**：V 因子 λ=0.25，36/36 滚动窗口为正，是全轮最稳结论（仍属 pseudo-OOS）。
9. 较稳证据：动态定投增益、风险预算前沿形状、OLD7/V4NEW 回放差。探索性：一切涉及 2024–2026 的"验证"。
10. 5%/4% 参考目标：均衡/低回撤配置在全窗口收益达标（7.7–13.8%）但连续 MDD 4.4–5.7% 超 4%；sleeve 口径满足 4% 的配置存在（外层 MDD ≤3.3%）。**严格双达标（含 305 组、连续口径）不存在**，已如实呈现前沿而非放宽目标。

## 9. 复现

```bash
python3 -m unittest discover -s tests -p "test_*.py" -q
python3 scripts/selection_v4_selection.py --boards reports/selection_parameter_v3/boards_2026-12-11 --caps reports/selection_parameter_v3/caps_asof.csv --out reports/selection_parameter_v4
python3 scripts/selection_v4_allocation.py --caps reports/selection_parameter_v3/caps_asof.csv --out reports/selection_parameter_v4/allocation
python3 scripts/timing_v4_recovery.py --out reports/selection_parameter_v4/timing
python3 scripts/selection_v4_dynamic.py --out reports/selection_parameter_v4/dynamic
python3 scripts/selection_v4_joint.py --configs reports/selection_parameter_v4/joint_configs.json --out reports/selection_parameter_v4/joint
python3 scripts/selection_v4_joint.py --configs reports/selection_parameter_v4/joint_configs_rolling.json --out reports/selection_parameter_v4/joint_rolling
```

局限：pseudo-OOS；SURVIVOR_PROXY；限额为 2026-12-14 快照静态情景；QDII T+N 与披露滞后未建模；赎回费阶梯未建模（统一 0.05%）；现金 0 收益。
