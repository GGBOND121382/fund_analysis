# TP2 止盈状态机审计与 V9 修复说明（2026-12-17）

## 1. 审计发现

V8 的 `fundkit/timing_v3.py` 在 TP2 卖出后执行：
- `armed = False`
- `peak = -inf`

下一次只要持仓收益仍满足 `gain >= g0`，就会立刻以当前价格重新武装。由于部分卖出通常不会让剩余持仓收益跌破门槛，同一次回撤过程可能反复触发部分卖出。

这与原研究任务书中“价格高于上次武装峰值且持仓收益达到 g0，或经历完整的非盈利到盈利转换，才允许重新武装”的规则不一致。它可能放大交易次数、现金比例和回测收益/回撤改善，故 V8 的 TP2 候选参数和所有含 TP2 的回测结果在修复复跑前不得晋级。

## 2. V9 状态定义

新增状态：
- `tp2_last_peak`：上一轮已经完成 TP2 卖出的跟踪峰值；
- `tp2_prev_gain_positive`：上一条 fresh 观测的持仓收益是否大于 0。

初次启动：
- 尚无上一轮 TP2 峰值时，只有 `gain >= g0` 才允许启动。

TP2 卖出后重新启动，满足以下任一条件：
1. 当前信号价格严格高于上一轮跟踪峰值，且 `gain >= g0`；
2. 持仓收益从非正值完整转换为正值（上一条 fresh 观测 `gain <= 0`，当前 `gain > 0`）。

否则保持 disarmed。单纯因为部分卖出后剩余收益仍高于 g0，不得重新启动。持仓全部清空后重置 TP2 episode。

状态只在 fresh 观测上更新，避免同一条旧信号被重复消费。

## 3. 回归测试

新增：
- `test_tp2_does_not_rearm_during_same_drawdown`：价格创峰后连续阶梯下跌，持仓收益仍为正时只允许本轮一次卖出；
- `test_tp2_rearms_after_a_new_high`：价格重新超过上一轮峰值并满足 g0 后，再次回撤应允许第二次卖出。

必须同时保留原有 `test_tp_reentry_redeploys_proceeds`，验证 TP 卖出结算后的分批再投入行为没有被破坏。

## 4. 必须重跑的实验

因为 V4/V8 TP2 网格和恢复变体调用同一个 `simulate()`，修复后必须重跑所有包含 TP2 的实验：
- TP2 固定回撤；
- TP2 波动率回撤；
- TP2 恢复/再投入变体；
- 如联合组合曾引用 TP2，则同步重跑联合回测。

不得沿用 V8 的 TP2 交易次数、参数 winner、收益或 MDD 结论。原参数网格保持冻结，不扩大搜索范围。TP1、SL1、SL2 若未启用 TP2，其结果不因本次状态机修复自动失效，但仍须按各自数据和验证门槛审计。

## 4.1 FIFO 成本核算偏差与统一修复

原任务书明确要求 FIFO 持仓成本。V8 中：
- timing_v3 单资产研究引擎对 SL/TP 均按全持仓比例削减每一笔 lot；
- final_strategy 联合回测的 SL1 分支按比例削减，而 TP 分支使用 FIFO；
- 在线 combo_step 的 SL1 分支同样按比例削减。

这会使同一交易路径在不同引擎中的剩余成本基础不同。V9 新增共享函数 fundkit/lot_accounting.py 的 fifo_redeem()，统一用于 timing_v3 的 SL/TP、final_strategy 的单资产 TP、联合批量回放的 SL/TP、在线 combo_step 的 SL/TP。FIFO 按 lot 进入顺序消耗单位；部分消耗某一 lot 时，剩余成本按该 lot 剩余单位比例保留。

新增 tests/test_lot_accounting.py 覆盖：部分消耗最早 lot、跨 lot 消耗、list/tuple 状态类型保持、超额赎回 fail-closed。该修复改变了历史交易成本路径，所有依赖 timing_v3 或 final_strategy lot accounting 的 TP/SL 实验必须使用同一 V9 版本重跑；不得沿用 V8 交易事件和参数胜者。

## 5. 验收

- 全量 Python 编译与 unittest 通过；
- 两个新增 TP2 状态机测试通过；
- 原 TP 再投入测试通过；
- 重跑报告记录代码 SHA、参数网格、数据 hash、事件数量和外层窗口；
- TP2 只有在内层事件覆盖、外层收益/风险、邻域稳定性均合格后才能进入联合组合；
- 在此之前维持 `RESEARCH_ONLY`，不进入最终执行策略。
