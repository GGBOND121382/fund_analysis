# M0 双榜

净值截止 2026-11-27；渠道状态捕获 2026-11-30 09:26:07.648437+00:00 至 2026-11-30 09:26:07.648437+00:00。
两套榜单共同候选集，先检查申购与赎回状态、锁定名称与定开元数据，再选代表份额。
限购金额须达到设定阈值。渠道快照不代表基金合同、费率或实时可交易保证。
收益集中度仅供审查，不构成自动否决。正对数收益贡献分母不含负收益；boundary_log 为首尾不完整月合计残差，不能归因于单一末月。
两套排名按原始事件抗跌指标打分；历史实验仅有一年形成日前特征、抗跌代理及七期开发样本。
完整基金目录状态见 all_catalog_audit；没有对缺失净值补零或强行补满前十。

## 运行信息

- 代码版本：2412221a4f75ffdd80b8ad8d4a5ee378dacb2adc（分支 codex/fund-analysis-all-fund-ranking-20261114）
- ASOF=2026-11-27，RUN_ID=20261130_172314，运行日期 2026-11-30
- 评分公式（固定，未调参）：
  - 综合收益榜 = 45%年化收益(SR) + 30%最大回撤(SD) + 15%冲击抗跌(SA) + 10%月度下行风险(SL)
  - 稳健收益榜 = 22.5%年化收益(SR) + 22.5%滚动3个月年化中位数(SM) + 30%最大回撤(SD) + 15%冲击抗跌(SA) + 10%月度下行风险(SL)
- 冲击窗口：2026-10-29 至 2026-11-13；--min-limit 500

复现命令：

```bash
python scripts/fetch_all_fund_rank_data.py \
  --data-dir data/all_funds --asof 2026-11-27 \
  --history-years 5 --workers 4 --refresh-catalog

python scripts/fetch_fund_trade_status.py \
  --output data/all_funds/status_20261130_172314.csv

python -m unittest discover -s tests -p test_m0_dual_boards.py -v

python scripts/run_m0_dual_boards.py \
  --asof 2026-11-27 --data-dir data/all_funds \
  --status data/all_funds/status_20261130_172314.csv \
  --shock-start 2026-10-29 --shock-end 2026-11-13 \
  --min-limit 500 --output reports/all_funds/m0_dual_2026-11-27_20261130_172314
```

## 数据覆盖率

- 全市场目录 28652 只；有效净值缓存 25974 只（90.6%）
- 净值恰好到 2026-11-27：24147 只；stale 1827 只（多为 QDII 滞后 1–2 日）；缺缓存 2678 只
- 四期限入榜：5y 4738 / 3y 6003 / 1y 7696 / 6m 7938
- 两榜共同入榜（consensus_top50）：5y 37 / 3y 37 / 1y 39 / 6m 38
- 未对缺失净值补零；全部排除原因见 all_catalog_audit_{horizon}.csv.gz 与 audit.json

## 验收核查

详见 VERIFICATION.md：份额去重、锁定剔除、限额规则、重点基金（009278/007640/003349/025368）、异常收益硬排除、双榜 TOP10 同花顺渠道现场核查（5 只东财可申购但同花顺未代销，已列明）。

## 同花顺可交易过滤版榜单（2026-12-02 追加）

官方榜单为东财渠道口径。同花顺口径过滤版（顺延补位至 TOP50 满员）见：

- `ths_open_top50_{board}_{h}.csv`、`ths_open_top10_{board}_{h}.csv`
- 剔除名单：`excluded_ths_untradeable_{h}.csv`（含 003155、006762、007640、010477、020530 等 34 只次）
- 生成脚本：`scripts/build_ths_open_boards.py`；同花顺状态缓存：`data/all_funds/ths_status_cache.csv`

同花顺 buy=0 表示该渠道未代销，不等于产品停售。
