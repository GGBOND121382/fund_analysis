# 长期多资产定投 v1 — M0–M8 消融实验报告

- 代码版本：7c76c92（分支 codex/fund-analysis-all-fund-ranking-20261114）
- 运行日期：2026-12-04；统一终点 2026-11-27；基准投入 1500 元/日（含原 305 元定投）；λ=0.25（默认）；费用双边各 5bp
- 数据质量：全部输入 PROXY（净值披露时点为规则推断 T+1/T+3 23:59，因子发布时间同理）；`--allow-proxy` 下运行
- 16 只基金、12 个投资单元，冻结规则 fundkit/long_dca_rules.py，未改任何公式/权重/阈值

## 1. 起点选择（按数据覆盖，不按收益）

| 候选起点 | 可用性 |
|---|---|
| 2024-01-02（示例） | 不可用：019736（建信纳斯达克100C?—019736）成立日 2024-03-22，此前无净值 |
| **2024-04-15** | ✅ 全部 16 只有可见净值；sp500 代表基金 017641 成立于 2023-04-06，此时动量窗口方满 253 日 |
| **2025-01-02** | ✅ |
| **2026-01-05** | ✅ |

## 2. 模型结果汇总（reports/long_dca/summary.csv）

| 起点 | 模型 | 状态 | TWR CAGR | XIRR | MDD | Calmar | 费用(元) | 买入次数 | 现金+应收占比 |
|---|---|---|---|---|---|---|---|---|---|
| 2024-04-15 | M0 固定 | OK | 8.57% | 5.69% | 5.96% | 1.44 | 415 | 10156 | 12.1% |
| 2024-04-15 | M1 现金流平衡 | OK | 8.32% | 5.45% | 5.24% | 1.59 | 416 | 8467 | 12.2% |
| 2025-01-02 | M0 | OK | 7.33% | 2.90% | 5.55% | 1.32 | 301 | 7361 | 12.4% |
| 2025-01-02 | M1 | OK | 7.06% | 2.72% | 5.08% | 1.39 | 302 | 6481 | 12.4% |
| 2026-01-05 | M0 | OK | -1.15% | -4.53% | 4.67% | -0.25 | 142 | 3482 | 13.0% |
| 2026-01-05 | M1 | OK | -1.36% | -4.95% | 5.02% | -0.27 | 143 | 3337 | 12.7% |
| 全部 3 起点 | M2–M8 | **DATA_BLOCKED** | — | — | — | — | — | — | — |

M1 相对 M0：三个窗口均小幅降低回撤（-0.7pp/-0.5pp/+0.35pp… 2026 窗口反而略差）且买入次数更少，TWR/XIRR 略低；现金流平衡在本样本未产生收益增益，差异量级约 0.3–0.6pp 年化。

## 3. M2–M8 阻断原因（未运行成功，不是零收益）

V/E 因子要求 12 个单元全部有数据（冻结规则，缺一即阻断，不允许缺失补零）。本次从本机网络环境实际可达的公开来源核实：

| 缺口 | 涉及单元 | 探测过的来源与结果 |
|---|---|---|
| 国内指数 PB 历史 | csi, active1–4 | 乐咕触发阿里安全验证（acw 验证码）；中证指数官网仅有 PE 接口（indexCsiDsPe）无 PB；蛋卷估值历史需登录；东财/百度接口反爬 |
| 纳指100 PE/EPS 历史 | nasdaq | danjuan 历史接口需登录；multpl/FRED 网络不可达（connection refused）；纳斯达克官方仅当前快照 |
| 标普500 PE/EPS 历史 | sp500 | S&P 官方 earnings xls 403；multpl 不可达 |
| 标普500等权 PE/EPS 历史 | spew | 无公开历史来源（且按规格不得用市值加权口径替代） |

**敏感性实验（λ=0/.25/.5 × 投入 1000/1500/2000，针对 M4/M8）因此未执行**——规格约定「仅在完整主实验有可用结果时」开展；M0/M1 本身无 λ 参数，预算敏感性不构成规格要求的实验，未擅自扩大实验范围。

## 4. 因子覆盖（data/long_dca/factors.csv，91436 行）

全部 PROXY（发布时间规则推断：国内 T+1 23:59；东财转引美国序列 T+2 23:59）。

| 单元 | 已覆盖因子 | 来源 |
|---|---|---|
| policy | yield, yield_chg20 | chinabond 国债曲线（日，2020-01 起） |
| short | yield, yield_chg20, credit_spread, credit_spread_chg20, dr007_chg20 | chinabond 国债+中短票AAA 同表同期限差；chinamoney FDR007 |
| pure | yield, yield_chg20, term_spread(10y-3y), credit_spread_chg20, dr007_chg20 | 同上 |
| gold | real_yield, real_yield_chg20, usd_chg20 | 东财美十年债 − 美CPI同比（事后实际利率代理，非TIPS；CPI用东财所载发布日期）；美元指数为东财 secid 100.UDI（DXY 代理 DTWEXBGS） |
| csi | pe, erp(=1/PE−10y国债), eps_yoy(=close/PE 派生) | 中证官方 PE（000300，2011 起）；收盘价腾讯 |
| active1(002849 基准中证800×65%) | pe, erp, eps_yoy（000906） | 同上 |
| active2(001069 基准申万消费品×80%) | pe, erp, eps_yoy（000932 中证800主要消费，**风格代理**） | 同上；申万指数无公开历史估值，代理已标注 |
| active3(004496 基准中证800×65%) | pe, erp, eps_yoy（000906） | 同上 |
| active4(001148 基准沪深300×65%) | pe, erp, eps_yoy（000300） | 同上 |
| nasdaq | 仅 real_yield_chg20 | pe/eps_yoy 缺失 |
| sp500 / spew | 无 | 缺失 |

采集器：`scripts/collect_long_dca_factors.py`（可重跑，失败项记入 factors.coverage.json）。

## 5. 数据修复记录（本次必要修复）

1. **东财 QDII equityReturn 系统性错误**：pingzhongdata 的 equityReturn 在美国假期后的净值日恒为 0.00（539001 全历史 119 处），与单位净值算术矛盾，导致 fetch 质检拒收、5 只 QDII 仅保留约 1 年历史、539001 完全缺失。
2. **独立源验证**：蛋卷基金历史（danjuanfunds.com）逐日比对——539001 3741 个重叠日净值 0 偏差、日收益最大偏差 0.005pp（舍入）；6 只基金均无分红/拆分、累计净值恒等于单位净值。结论：单位净值算术即总收益，equityReturn 字段错误。
3. **重建**：`scripts/rebuild_qdii_nav.py` 重建 539001/019736/019441/019172/016452/017641 全历史缓存（源标记 eastmoney_unit_nav_arithmetic_danjuan_verified），096001 常规补采至 11-27。
4. **无更早历史是真成立日**：019736(2024-03-22)、019441(2023-09-27)、019172(2023-09-25)、017641(2023-04-06)、016452(2022-11-29) 的缓存起点即基金成立日（双源一致），非采集缺失。
5. 017641 在 2023-05-26 有 1 处东财/蛋卷日收益不一致（1.52% vs 2.32%，蛋卷缺前一日行所致），净值水位一致，采用东财算术。

## 6. 交易与合规核查

- 每日组合净值、回撤、仓位、现金：`*_wealth.csv`（含 weight_* 仓位列、drawdown、cash、receivables、risk_level）
- 交易明细：`*_trades.csv`（date, code, side, amount, fee, reason）
- 订单取消：2024/2025/2026 起点分别 36/15/6 次，全部为 539001 在美国假期（如 2026-01-19 MLK、2026-11-26 感恩节）无当日净值所致，符合「无当日净值订单取消」规则
- 静态限购场景：replay 默认 QDII 日限购 = FIXED 表（019441:5 元、096001:50、其余 10），已与 2026-11-30 渠道快照核对一致；002849 当前限购 1000 元/日（国内基金，冻结代码默认不限），历史限购不可得——**不能宣称精确模拟实盘申购**
- 无期末强制清仓；现金不计息；7 日内赎回 1.5% 惩罚性费率 FIFO

## 7. 复现命令

```bash
git checkout codex/fund-analysis-all-fund-ranking-20261114  # 7c76c92
python -m unittest discover -s tests -p test_long_dca.py -v
python scripts/rebuild_qdii_nav.py --codes 539001 019736 019441 019172 016452 017641 --asof 2026-11-27
python scripts/fetch_all_fund_rank_data.py --data-dir data/all_funds --asof 2026-11-27 --history-years 5 --codes 096001 --refresh
python scripts/prepare_long_dca.py
python scripts/collect_long_dca_factors.py
python scripts/run_long_dca.py --allow-proxy --starts 2024-04-15 2025-01-02 2026-01-05 --end 2026-11-27 --output reports/long_dca
```

## 8. 已知局限

- 标的是事后选定的 16 只，结果不是样本外选基证据
- 全部输入 PROXY；若后续获得乐咕/蛋卷登录态或 FRED 可达，补齐 PB 与美股估值后 M2–M8 方可运行
- 汇率风险已内含人民币净值，未单独建模（规格约定）
- active2 的 000932 为风格代理，非基金真实持仓估值
