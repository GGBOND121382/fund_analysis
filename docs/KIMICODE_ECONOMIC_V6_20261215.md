# V6 经济学驱动的择时与风险预算：实施及验收协议

基线 3fdf3df1。目标：长期净 TWR 年化 >=5%，组合连续单位化 MDD <=4%（研究验收目标，绝不保证未来）。保持每日固定 305 元各基金定投金额，预算由用户决定。所有 2024–2026 数据已见，不得称为真正样本外。当前提交为 P0 修复及 P1 可执行诊断；**没有替用户选择新交易参数**。

## P0 先重新建立可信基线
- V4 修复按 fold 对齐的 NaN、内层事件计数及基点列名；至少 3 个有效内层折、3 次卖出且覆盖 2 折，否则无优胜。
- timing_v3: t-1 信号、t 成交；减少申购的资金进入现金；缺少相邻真实 NAV 的日子不发信号。QDII 仍为披露时序代理，不是实盘成交。原报告结果必须标 STALE_PRE_V6，不覆盖原文件。
- portfolio_v3: 水位决策采用滞后净值（默认一参考交易日）；direct 模式隔离估值倾斜。V5 增加 direct V，对照 A'静态 / B_direct / C_waterfill / B_gap 四组，统一挂牌费率和当前限额场景。实际 QDII 披露时点、基金阶梯赎回费、现金收益、限额历史尚需补证，不能静默假设。
- 运行全部 unittest；核对外部现金流守恒、当日 NAV 变化不改变当日订单计划、非交易日不成交。核对旧引擎 R0 对账及每腿每日限额，修复任何回归失败后再跑。

## P1 先检验因子，不搜索 TP/SL 阈值
执行 scripts/selection_v6_diagnostics.py，输出 factor_metrics.csv、factor_predictions.csv、coverage.csv、exit_event_attribution.csv、risk_frontier_train/test.csv、manifest.json。P1 使用可得时点、月频形成、1/3/6/12 月预期超额收益、扩展窗口单因子 OLS 和历史均值基准、只用已完成标签。经济方向事前固定，信用利差水平不预设方向；24/36 个已完成月度标签仅是最低样本敏感性，不是最佳参数。长周期标签重叠，必须另算非重叠相位稳健性、按时间块的置信区间；不能以某个最优 IC 就晋级。前 2024 年诊断与已见的 2024+ 窗口分列，严禁拿后者选参后再称 OOS。

- ERP/盈利收益率、债券收益率、期限结构、信用利差：先检验收益预测能力与信号覆盖，ERP 是 proxy；主动权益使用真实风格基准优先，沪深300代理只用于初筛。
- 黄金实际利率、美元、人民币汇率缺数据则 DATA_BLOCKED，不以股债因子替代。海外指数必须区分人民币收益与外币收益；指数总回报可作长历史信号研究，不可作为基金成交净值。
- 债券信用止损：补公开信用评级/展望、信用利差、久期、流动性和基金持仓 as-of；区分利率冲击与信用恶化。基金经理变更、风格漂移、负相对收益用可得日期。没有持仓信用或风格数据不得把信用警告升级为自动卖出。
- 沪深300趋势止损：仅测试已有文献支持的 3/6/12 月时间序列动量及双均线基准；用触发后实际资产/短债/现金收益的事件归因验证，不从外层挑最优均线。

## P2 组合风险预算（高优先级）
P1 frontier 为静态、共同日期、无摩擦研究 proxy，完整 305 组历史短时自然 DATA_BLOCKED，不可用未来成立基金回填。另做长历史资产类别指数 proxy 前沿与完整可交易基金回放，分开结论。以完整配置及用户实际初始资产（本地快照、脱敏输出）为输入；新增资金固定组保护不代表存量权重无需风险管理。
1. 以现有 OLD7/V4NEW 和基础权重为起点，先比较不同风险资产缩放比例 s in [0,1]，分辨率 0.01（数值求解精度，不是拍脑袋交易参数）；减少部分分配到原有低风险债券组。严格在训练窗口内，选择净 TWR 最大且 MDD<=4% 的候选；无法双达标报告真实前沿，不放松用户目标。
2. 协方差候选用历史滚动估计与 EWMA（RiskMetrics 0.94 仅对照，另用训练内波动率预测 QLIKE 选择衰减率）；风险贡献 RC_i=w_i(Sigma w)_i/sqrt(w'Sigma w)。动态方案以 Moreira-Muir 的逆方差缩放与目标波动率逆标准差缩放为独立对照，禁止杠杆；风险目标从训练静态风险前沿的可行波动水平确定，而非宣称 4% MDD 等于某个年化波动率。
3. 比较固定目标、允许自然漂移、仅新增资金纠偏、允许存量减仓的阈值再平衡。阈值候选取训练期自然权重偏离的经验分位（含不交易/按月完全再平衡对照）；选择训练内净收益、MDD、换手与成本的有效前沿。优先现金流纠偏；资金不足且风险预算仍违反才卖出。任何卖出必须以 t 时已知信息决定、后续实际 NAV 执行，到账后才能买，逐批费用、锁定、限额不能绕开。限制 QDII 恢复成本，禁止将赎回资金瞬间重新买入。
4. 风险匹配静态对照：按训练期平均风险资产权重/波动估计匹配并冻结，报告实际测试风险暴露差异；不得用测试期调静态权重。报告净 TWR、XIRR、MDD、CDaR、日均暴露、换手、现金、费用、极端窗口，不以收益增益作为所有防御策略的硬门槛。

## P3 因子通过后才校准择时/动态定投
- 估值动态定投四组消融：静态、纯估值、纯缺口、估值+缺口；lambda=0 是必要基线。lambda 在训练内以实际估值分布构造连续有界倾斜，按净收益/MDD 前沿选择；现有 .25 仅复现实验候选，不直接确定为最终参数。
- 将 V4 已有的 252 日止损+快速恢复当作基准而非优胜。因子通过且风险匹配下有效才进入交易校准；减仓幅度由组合风险预算反推，恢复以风险预算恢复及信号解除为准，不单凭历史成本价。检查卖出/再入场实际配对收益与费用。
- 单资产因子不通过时禁止为了追求回测收益扩大规则网格。置信区间宽、样本不足 -> UNVALIDATED。无真实留出集 -> SHADOW_ONLY。前瞻影子运行冻结模型参数。

## 执行命令（在本地 V6 分支）
```bash
python3 -m unittest discover -s tests -p "test_*.py" -q
python3 scripts/timing_v4_recovery.py --out reports/economic_v6/timing_repaired
python3 scripts/selection_v5_flow.py --configs reports/selection_parameter_v4/joint_configs.json --caps reports/selection_parameter_v3/caps_asof.csv --out reports/economic_v6/flow_repaired
python3 scripts/selection_v6_diagnostics.py --events reports/economic_v6/timing_repaired/timing_events.csv --out reports/economic_v6/diagnostics
```
P2/P3 交易引擎扩展和完整嵌套复跑由本地继续实施，不得把 P1 静态 proxy 或这份协议标为完成 P2/P3。先出 P0/P1 结果，再按上面固定逻辑计算训练参数、冻结和复验，不手选最优结果。最终报告每个模块 PASS/REJECT/DATA_BLOCKED，任何配置若未达到 5%/4% 明示。

## 学术依据（供复核）
- Kaminski & Lo (2014), When Do Stop-Loss Rules Stop Losses?, JFM, doi:10.1016/j.finmar.2013.07.001.
- Moskowitz, Ooi & Pedersen (2012), Time Series Momentum, JFE, doi:10.1016/j.jfineco.2011.11.003.
- Moreira & Muir (2017), Volatility-Managed Portfolios, JF, doi:10.1111/jofi.12513.
- Campbell & Shiller (2001), Valuation Ratios and the Long-Run Stock Market Outlook, https://www.nber.org/papers/w8221.
- Welch & Goyal (2008), A Comprehensive Look at the Empirical Performance of Equity Premium Prediction, RFS, doi:10.1093/rfs/hhm014.
- Cochrane & Piazzesi (2005), Bond Risk Premia, AER, doi:10.1257/0002828053828581.
- Vanguard threshold rebalancing research: https://workplace.vanguard.com/insights-and-research/perspective/portfolio-rebalancing-navigating-volatility-in-vanguard-target-retirement-funds.html.
