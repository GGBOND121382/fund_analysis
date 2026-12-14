# Selection V4 — P0 Bug 修复与一致性审计

代码基线：V3 冻结提交 `17e8682`；本审计对应 V4 P0 修复提交（见文末）。
数据截止：净值 2026-12-11；因子 `data/factors/daily.csv` 已补齐至 2026-12-11（修复前止于 2026-12-04）。

## BUG-1：可行性判断口径错误（selection_v3_portfolio.py）

- **位置**：`scripts/selection_v3_portfolio.py` 原 180–189 行。
- **问题**：旧 `feasible` 只判断每折 `MDD<=4%`，未把链式 `TWR>=5%` 纳入。
  复核 V3 结果：`portfolio_defensive/allocation_trials.csv` 135 条旧 feasible 记录中
  **129 条 chain_twr<5%**（与任务书 §3.1 的独立核查一致）。主网格 180 条不受影响
  （其 TWR 均≥5%）。
- **修复**：改为五个独立分类字段，仅作评价、不作入榜门槛——
  `return_target_met`（链式 TWR≥5%）、`drawdown_target_met`（全部有效折 MDD≤4%）、
  `joint_target_met`、`data_valid`（无 DATA_BLOCKED 折）、`execution_valid`
  （各腿日申购额 ≤ 限额快照）。保留 `feasible` 列作为 `joint_target_met` 的兼容别名。
- **影响**：仅标签口径；历史回测数值（各折 TWR/MDD/XIRR）不变，无需重跑 V3 回测。

## BUG-2：未来净值回填（selection_v3_final.py + timing_v3.py）

- **位置**：`scripts/selection_v3_final.py` 原 85–88 行（`ffill` 后首部 NaN 用 `bfill` 回填）。
- **问题**：`bfill` 用基金未来首个净值填充窗口起点之前的日期，属于未来数据泄漏；
  且 ffill 后在无真实净值的日期（QDII 休市等）仍以陈旧价格执行申购。
- **修复**：
  - final 脚本改为直接传含 NaN 的真实价格，不做任何填充；
  - `fundkit/timing_v3.py` `simulate()` 新增 NaN 语义：NaN 日不执行任何订单、
    信号保持静默，未使用的当日申购款留在腿内现金（与 `portfolio_v3` 口径一致，
    不做后续再投入）；持仓按最近真实价格估值；`np.nanmax` 修复了前导 NaN 会
    使 SL2 的 `h_peak` 变 NaN、从而静默禁用止损的隐患。
- **影响量化**（V3 → V4 修复后，同窗口 2024-04-15→2026-12-11）：

  | 组合 | TWR 旧 | TWR 新 | MDD 旧 | MDD 新 |
  |---|---|---|---|---|
  | TP0_SL0 | 5.945% | 5.938% | 4.184% | 4.181% |
  | TP1_SL0 | 5.847% | 5.847% | 3.845% | 3.841% |
  | TP0_SL1 | 5.590% | 5.580% | 3.962% | 3.959% |
  | TP1_SL1 | 5.436% | 5.429% | 3.634% | 3.631% |

  差异 ≤0.007pp（本配置中 019736 成立日 2024-03-22 早于窗口起点，bfill 实际未
  触发；修复消除的是这一类泄漏隐患而非本组结果）。新增回归测试 3 项
  （`tests/test_selection_v3.py`：前导 NaN 无未来泄漏、中段 NaN 资金守恒、
  SL2 前导 NaN 防护），全套 307 项测试通过。

## BUG-3：数据截止口径不一致（factors 12-04 vs 净值 12-11）

- **问题**：V3 REPORT 称最终回测截止 2026-12-11，但交易日历取自
  `data/factors/daily.csv` 的 csi300 非空日期，该文件止于 2026-12-04，
  实际回测只到 12-04；`final_manifest.json` 如实记录 12-04，报告与清单矛盾。
- **修复**：重建 `daily.csv` 至 2026-12-11：国债收益率（chinamoney）与金价
  （SGE）补齐成功；`ak.index_zh_a_hist` 接口断连，CSI300 改用
  `ak.stock_zh_index_daily_tx(sh000300)` 补齐（12-04 收盘价两源一致 4005.79，
  已交叉核对）。重跑 final：`window=["2024-04-15","2026-12-11"]`，
  与折定义、报告口径一致。

## BUG-4：报告内部矛盾（V3 REPORT §7）

- **问题**：V3 REPORT 第 74 行先称"最后一个部分折所有组合 TWR 为负"，随即声称
  "止盈+止损组合在该窗口同时满足 TWR≥5% 与 MDD≤4%"，两句互相矛盾。
- **核实**（修复后重跑）：最后一个部分折 2026-04-15→2026-12-11（约 0.66 年，
  年化）四个组合 TWR 分别为 -0.92% / +0.14% / -1.42% / -0.68%，全部远低于 5%；
  "同时满足"一说为错误陈述，已在 V4 报告删除该结论，该窗口结果仅作分折展示。
- **附加修正**：整体窗口 TP0_SL0 的 TWR 5.94% ≥5% 但 MDD 4.18% >4%，
  联合参考目标未达成——V4 起该目标降级为评价基准（任务书 §二），不再触发
  NO_FEASIBLE 终止。

## BUG-5（无缺陷，核查通过）：模拟器口径一致性

| 项目 | timing_v3.perf_stats | portfolio_v3 | final.combine | 结论 |
|---|---|---|---|---|
| TWR 单位净值法 | unit*=W/(prev+flow) | 同 | 同 | 一致 |
| XIRR（brentq 外部现金流） | 同 | 同 | 同 | 一致 |
| MDD（单位净值峰值） | 同 | 同 | 同 | 一致 |
| 申购/赎回费 | 0.05%/0.05% | 0.05%/0.05% | 经 timing 腿 0.05% | 一致（简化口径，报告注明） |
| 赎回到账 | settle 3 个交易日 | settle 3 | settle 3 | 一致 |
| 现金收益 | 0（rf 仅用于信号门槛） | 0 | 0 | 一致 |
| 未成交申购款 | 留现金不再投入（本次统一） | 留现金不再投入 | 同 | 一致 |
| QDII 净值滞后/休市 | NaN 日不交易 | NaN 日不买 | NaN 日不交易 | 一致；未建模 T+N 确认滞后（记录为局限） |

- **限额核查**：最终 16 腿日申购额全部 ≤ 渠道限额快照
  （`caps_asof.csv`，known_at=2026-12-14，东财；019736/539001/019441/019172/
  016452/017641 LIMITED 10/10/5/10/10/10，096001 LIMITED 50，002849 LIMITED 1000，
  其余 OPEN）。全部 `execution_valid=True`。
- **遗留局限**（如实记录，未修）：①限额为当前快照静态情景，无历史限额序列；
  ②QDII 申购 T+2 确认与净值披露滞后未建模；③赎回费按持有期阶梯（如 <7 天
  惩罚性费率）未建模，统一 0.05% 偏宽松；④现金按 0 收益处理（偏保守）。

## 复现

```bash
python3 -m unittest discover -s tests -p "test_*.py" -q   # 307 项通过
python3 scripts/selection_v3_final.py --out reports/selection_parameter_v4/final
```
