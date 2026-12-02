# 双榜验收核查报告（VERIFICATION）

- 榜单：M0 双榜（综合收益榜 45/30/15/10 + 稳健收益榜 22.5/22.5/30/15/10）
- ASOF（净值截止）：2026-11-27
- 运行时间：2026-11-30（RUN_ID=20261130_172314）
- 代码版本：2412221a4f75ffdd80b8ad8d4a5ee378dacb2adc
- 渠道状态快照：data/all_funds/status_20261130_172314.csv（28356 只，2026-11-30T09:26 UTC，天天基金 fund_purchase_em）

## 1. 全市场扫描确认

audit.json 记录 catalog_codes = 28652（完整目录，非旧榜前 200 候选）。四期限排名规模：

| 期限 | ranked | both_top10 | both_top50 |
|---|---|---|---|
| 5y | 4738 | 4 | 37 |
| 3y | 6003 | 5 | 37 |
| 1y | 7696 | 8 | 39 |
| 6m | 7938 | 6 | 38 |

## 2. 净值覆盖率（nav_coverage.csv）

- 有效缓存：25974 / 28652（90.6%）
- 净值恰好到 2026-11-27：24147 只
- 截止日缺净值（stale）：1827 只，主要为 QDII/披露滞后 1–2 个交易日（11-25 计 854 只、11-26 计 709 只），被排除在排名外
- 缺缓存：2678 只（missing_cache）
- 采集失败原因（fetch_audit.csv）：missing_daily_nav 800 只；其余为「单位净值与累计收益对账不符」（unreconciled_nav_return，逐日列明），无网络类失败，未做无谓重试
- 未对任何缺失净值补零或强行补齐

## 3. 筛选规则核验

- 份额去重：四期限 full_rank 的 product_key 重复数均为 0
- 锁定/定开/封闭剔除：full_rank 中名称含「持有/定开/定期开放/封闭/滚动」的基金数为 0；is_long_periodic 全为 False
- 申购状态：仅 OPEN/LIMITED；赎回状态：全部 OPEN
- 限额规则（--min-limit 500）：LIMITED 份额最低限额 = 500 元（达标）；full_rank 中 max_subscription_amount=0 的 89 只全部为 OPEN（开放申购即无限额，0 仅表示无限额记录），不违反规则
- 评分数列无 NaN（无零填补）：score_comprehensive / score_robust NaN 数均为 0

## 4. 重点基金核查

| 代码 | 名称 | 5y | 3y | 1y | 6m | 净值来源 |
|---|---|---|---|---|---|---|
| 009278 | 同泰恒兴纯债A（利率债） | comp 27 / robust 119 | comp 260 / robust 926 | comp 8 / robust 134 | comp 11 / robust 172 | fund_nav |
| 007640 | 宏利永利债券（中长纯债） | comp 118 / robust 480 | comp 361 / robust 621 | comp 9 / robust 70 | comp 1 / robust 2 | fund_nav |
| 003349 | 长信稳益纯债A（中长纯债） | comp 100 / robust 59 | comp 385 / robust 404 | comp 5 / robust 2 | comp 5 / robust 3 | fund_nav |
| 025368 | 东财启和混合A（偏债混合） | 未入榜（期限起点缺历史） | 未入榜（期限起点缺历史） | 未入榜（期限起点缺历史） | comp 94 / robust 39 | fund_nav |

025368 为次新基金，5y/3y/1y 期限起点无历史净值，按规则不入榜，排除原因明确记录于 all_catalog_audit；6m 窗口满足数据要求并正常入榜。四只基金净值来源均为 fund_nav（真实净值复权），非指数代理。

## 5. 异常收益核查

目录级风险标记（待核验）在 four horizons 的数量：

| 期限 | 目录标记总数 | 其中进入 full_rank | 进入任一榜 TOP50 |
|---|---|---|---|
| 5y | 966 | 0 | 0 |
| 3y | 1204 | 0 | 0 |
| 1y | 1116 | 0 | 0 |
| 6m | 1168 | 0 | 0 |

标记类型：低波类别单日涨跌超过 3% 待核验、SMOOTHING_REVIEW、FLAT_NAV_REVIEW、STALE_NAV_SUFFIX_REVIEW。上述标记均为硬排除，未进入排名，榜单前列无未核验的异常收益基金。

## 6. 双榜 TOP10 实际申赎核查（同花顺渠道，2026-11-30 现场查询）

见 ths_top10_trade_check.csv（48 只去重代码，逐只查询 fund.10jqka.com.cn）。

- 43 / 48：同花顺可申购（含 11 只「限制大额」，赎回全部开放）
- 5 / 48：同花顺渠道显示 buy=0「暂不支持交易」（未代销），但东财渠道状态为 OPEN/LIMITED：
  - 003155 中加丰尚纯债债券A（5y comp#4 / robust#1）
  - 006762 国泰聚享纯债债券A（1y comp#7 / robust#1、6m robust#8）
  - 007640 宏利永利债券（1y comp#9、6m comp#1 / robust#2）
  - 010477 景顺长城景泰益利纯债债券A（5y comp#10 / robust#2）
  - 020530 汇安中债0-3年政金债指数A（1y robust#4、6m robust#6）

结论：这是渠道代销差异（同花顺未代销 ≠ 全市场不可交易），东财渠道快照显示可申购，按既定筛选标准保留入榜；若用户仅通过同花顺渠道交易，应避开上述 5 只。渠道快照为「当前可交易性」证据，不代表基金合同保证。

## 8. 同花顺可交易过滤版榜单（2026-12-02 追加）

官方榜单按任务书规定以东财渠道快照过滤；应用户要求，追加同花顺渠道口径的过滤版榜单，不改官方结果。脚本：`scripts/build_ths_open_boards.py`（按排名顺序逐只查询同花顺 fund.10jqka.com.cn，剔除 buy!=1 或 sgstat 非开放/限制大额的基金，顺延补位至 TOP50 满员；状态缓存于 data/all_funds/ths_status_cache.csv）。

产出（本目录）：

- `ths_open_top50_{board}_{h}.csv`、`ths_open_top10_{board}_{h}.csv`（board = comprehensive/robust，h = 5y/3y/1y/6m）
- `excluded_ths_untradeable_{h}.csv`：原榜 TOP50 内被同花顺口径剔除的基金及原因（5y 剔除 6 只、3y 0 只、1y 13 只、6m 17 只）
- `ths_open_boards_summary.csv`：各榜查询与剔除统计

剔除样例：003155、006762、007640、010477、020530、003452、018137 等，原因均为「同花顺暂不支持交易」（渠道未代销，东财渠道仍可申购）。007640 原为 6m 综合榜第 1，同花顺口径下被剔除并顺延补位。

口径说明：同花顺状态为 2026-12-02（部分为 2026-11-30 缓存）现场查询的「当前可交易性」证据，晚于 ASOF 2026-11-27，不回填历史榜单；buy=0 表示同花顺渠道未代销，不代表产品停售或全市场不可交易。

## 7. 口径与已知限制

- 渠道状态为当前快照（捕获晚于 ASOF），非历史 PIT，不构成合同/费率核实
- 未做任何评分公式、权重、阈值的修改；未运行 M1–M7/EB/Bootstrap
- 收益集中度等指标仅供审查，不构成自动否决
- 榜单为研究结果，非实盘推荐
