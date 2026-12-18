# KimiCode V9 执行任务书（2026-12-17）

目标分支：codex/selection-research-v9-20261217
基线：V8 audit 分支 codex/audit-v8-20261217
研究设计：docs/SELECTION_RESEARCH_V9_DESIGN_20261217.md

## 0. 总原则

本任务不是扩大参数网格，也不是重新调 M0 权重。先修复比较口径，再检查真实数据是否足以支持分类模型。不得修改保护定投金额，不得自动下单，不得把 pseudo-OOS 写成 OOS。

## 1. P0：同步分支并完成代码回归

在本地仓库根目录：

```bash
git fetch origin
git checkout codex/selection-research-v9-20261217
git pull --ff-only origin codex/selection-research-v9-20261217
python -m compileall -q fundkit scripts
python -m unittest discover -s tests -p "test_*.py" -v
```

必须重点核验新增测试：
- test_score_products_respects_representative_order
- test_score_products_filters_incomplete_share_before_dedup

同时人工核对：
- 当前榜的 representative_order=("front_fee","code") 确实生效；
- 历史回放默认按 code 选代表份额，只能标为成本代理；
- 前端费最低不等于完整持有成本最低，报告不得夸大为 total-cost optimal。

若测试失败，先定位和修复；不得跳过失败测试或修改测试来迎合实现。

## 2. P1：本地原始数据盘点（不先跑优化）

原始净值缓存不在 GitHub 连接中，必须在 KimiCode 本地环境检查。先生成 reports/selection_v9/data_inventory/，至少包含：

1. 当前基金目录和历史基金目录：形成日是否可重建；是否包括清盘、合并和转型产品。
2. NAV：各产品起止日期、频率、重复日期、缺失率、总回报/单位净值口径、复权处理、公布时间。
3. 产品/份额映射：product_id、share_class_id、A/C 等份额关系、底层组合是否相同。
4. 交易约束：历史与当前申购/赎回状态、限额、最低申购额、渠道、known_at/effective_at。
5. 费用：申购费折扣、赎回费阶梯、销售服务费、管理费、托管费；区分 NAV 已扣费用与交易时另扣费用。
6. 主动权益基准与因子：基金合同基准、风格基准、市场/规模/价值/动量因子、币种、发布时间。
7. 债券风险因子：国债期限结构、政策金融债收益率、评级信用利差、流动性利差；可得时核对持仓久期、评级和集中度。
8. 指数基金：精确 underlying_index_id、指数总回报、分红和汇率数据。
9. 记录每个数据文件的 hash、来源、覆盖期、quality、published_at/known_at。

输出：
- data_inventory.csv
- data_coverage_by_asset.csv
- data_quality_issues.csv
- data_source_manifest.json

不要用文件名猜字段，不要把 PROXY 标记改成 VERIFIED。发现数据缺失时，明确标注 DATA_BLOCKED，不得填零或前向填充未来数据。

## 3. P2：先补齐正确的选基基准

新增独立脚本，建议命名 scripts/selection_v9_benchmark.py；不要覆写 V7/V8 输出。

每个 formation × peer_group × horizon × hold_period，至少比较：
- PEER_EQUAL：形成日全部合格同类基金等权组合；
- CATEGORY_INDEX：同类可投资指数/合同基准（有可靠数据才生成）；
- M0_TOP1 / M0_TOP3 / M0_TOP10；
- PURE_RETURN_TOP1 / TOP3 / TOP10；
- 原有其他评分规则作为诊断对照。

要求：
- EQUAL_SCORE 与 PEER_EQUAL 必须使用不同名称；EQUAL_SCORE 只代表评分指标等权。
- 同一形成日、同一可投资基金池、同一执行日、同一持有期、同一费用口径。
- 选择信号只能使用 formation 当日已知数据；按下一可执行 NAV 成交。
- Top-k 组合采用等初始资金、买入后持有，不得无意间每日再平衡。
- PEER_EQUAL 必须确实使用形成日同类全体合格基金，不得以 Top-k 的 EQUAL_SCORE 代替。
- 如同类基金无法建立可靠的共同估值/成交日历，不得任意 forward-fill；输出 DATA_BLOCKED，并另报可比的个体基金横截面统计，不能称为组合基准。
- 交易费用优先使用历史真实费率；历史费率缺失时，只能做明确的费用代理/敏感性结果。
- 清盘/合并基金未来结果缺失不能静默剔除；无法还原的结果进入 missing-outcome audit。
- 历史基金池若不是 point-in-time 完整全集，整体标记 SURVIVOR_PROXY / SEEN_HISTORY。

输出：
- peer_benchmark_trials.csv
- peer_benchmark_summary.csv
- selection_paired_deltas.csv
- selection_fold_audit.csv
- benchmark_manifest.json

指标至少包含净收益、最大回撤、下行风险、配对收益差、配对回撤差、胜率、样本数、缺失结果数、成交费用和换手。Top1/3/10 分开统计，不得把不同 horizon/hold_period 混在一起。

## 4. P3：按资产类别构建模型（仅限数据支持的类别）

主动权益：
- 先按合同基准/风格分 peer group；
- 有可靠本土因子时估计净 alpha；没有时仅报告基准超额和 IR，并标记 PROXY；
- 36m 为主要评价窗，60m 作长期一致性检查，12m/6m 作近期诊断；
- 报告 MDD、下行风险、最差滚动 12m、基准偏离、费用和经理/风格变更；
- 不得用美国因子冒充中国市场因子。

债券：
- 至少区分短期政策金融债、短债/中短债、中长利率债、高等级信用债、一般信用债、可转债、固收+；
- 用期限结构和信用风险匹配基准；缺久期/评级/利差数据时不做跨风险组排名；
- 报告收益、超额、MDD、下行风险、最差滚动 3/6/12m。

指数基金：
- 必须按 exact underlying_index_id 分组；
- 报告 tracking difference、tracking error、总费用、规模/流动性；
- 缺精确指数总回报时标记 DATA_BLOCKED，不以原始收益率排名替代。

黄金：
- 只与人民币计价、含分红/汇率口径一致的黄金基准比较；
- 缺汇率或基准数据时不得将美元价格收益直接当作人民币基金收益。

不要求所有类别强行产出综合分。主指标、风险约束、并列规则应逐类写清楚；没有依据的权重不得新增。

## 4.5 P3 前置：TP2 状态机修复与复跑

先阅读 docs/TIMING_V9_AUDIT_20261217.md。V8 的 TP2 卖出后会清空 peak 并在 gain 仍高于 g0 时立即重武装，可能在同一轮回撤中连续减仓。

本分支已修复状态机并新增两个回归测试。必须先运行：
```bash
python -m unittest discover -s tests -p "test_selection_v3.py" -v
python -m unittest discover -s tests -p "test_timing_v4.py" -v
python -m unittest discover -s tests -p "test_lot_accounting.py" -v
```

必须核对 timing_v3 与 final_strategy 的全部 SL/TP 卖出分支均调用 fifo_redeem；不得残留按持仓比例削减每一笔 lot 的实现。FIFO 回归测试必须通过。timing_v4_recovery 的 risk-free 数据只允许对已知观测向前填充；资产交易日历上仍有缺失或非法值时必须 DATA_BLOCKED，不得 fillna(0)。

之后仅对沪深300重跑冻结网格和恢复变体，原搜索范围不变：
```bash
python scripts/timing_v4_recovery.py --assets csi300 --out reports/selection_v9/timing_csi300
```
该命令包含 TP1/TP2/SL1/SL2 的原有注册候选和相应恢复变体，数据路径使用本地默认缓存；不要跑其他资产的交易参数，除非另有数据依据和单独任务。不得沿用 V8 的 TP2 winner、事件数、收益或回撤结论。V9 的 timing_parameter_summary 中 event_coverage_ok 只表示内层事件覆盖和数值完整，evidence_status=INNER_SCREEN_ONLY；绝不能称为策略 validated 或外层通过。TP2 保持 RESEARCH_ONLY，直到内层、外层和邻域稳健性全部通过。另运行 `python -m unittest discover -s tests -p "test_timing_v4.py" -v` 验证该标签语义。

## 5. P4：历史形成日验证

- 主要持有期 6 个月；12/36 个月作为独立敏感性，不混合。
- 形成日按半年滚动，测试窗口非重叠；标签跨越训练/测试边界的样本剔除。
- 每个外层形成日只使用此前可得的目录、费率、因子、基准和净值。
- 若不足 8 个独立非重叠 6 个月测试形成日，或缺 PIT 基金全集，标记 OOS_UNDETERMINED / SURVIVOR_PROXY；不得降低门槛。
- 当前 2024-2026 已见历史只能标为 pseudo-OOS。
- 任何新模型不得只凭训练期 Top-k 胜率晋级。

## 6. P5：报告和停止规则

报告必须包含：
- V8 与 V9 代码 SHA、数据 hash、运行命令、运行时间；
- 数据覆盖和所有阻塞项；
- 旧报告 EQUAL 口径更正；
- 份额代表规则修复和测试结果；
- PEER_EQUAL、CATEGORY_INDEX、M0、PURE_RETURN 的同窗对比；
- 各资产类别可比组、指标、费用、风险和交易约束；
- 所有失败/缺失/不适用结果。

停止规则：
1. 基准数据不可得，不做“选基胜率”结论。
2. PIT universe 不完整，不做真正 OOS 声明。
3. 因子/债券风险暴露缺失，不计算虚假的 alpha。
4. M0 或新模型未在独立外层窗口稳定优于 PEER_EQUAL，不晋级。
5. 不满足证据时保持当前冻结模型为描述性基线，不自动换标的。

## 7. 本轮完成定义

P0 代码测试全部通过；P1 数据清单完整；P2 正确基准生成或明确 DATA_BLOCKED；P3 只对可用数据类别给出模型；P4 外层验证口径正确；P5 报告和工件齐全。

不得只提交脚本、空表、旧榜单或测试通过截图作为完成。
