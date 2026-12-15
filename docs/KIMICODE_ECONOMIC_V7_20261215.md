# V7：取消绝对目标，标的筛选与收益风险前沿

基线 V6 238b17c。5%/4%仅历史参考，不再用于新流程任何晋级/筛选。旧 V6 复现脚本与报告冻结，不覆盖或误称 V7。用户固定日投305元不变，1500元是研究预算。无实盘自动交易。

## P0 必须重算特征
V3 的 L 曾读取形成日所在月的未来月末 NAV。已修复：只用形成日前完整月份。重算所有历史及当前特征；旧榜单不能作为新特征。检查半年指标覆盖、RF 时点、停牌/清盘/当前目录幸存者偏差。当前目录不是 PIT，故报告 survivor proxy。

## P1 标的筛选
`selection_v7_boards.py` 在产品层去重后做同类百分位；原8组权重及纯收益对照，四期限，三个融合候选分别输出，未来6/12/36个月实际等权篮子收益/回撤；6个月是主要选择期，12/36为敏感性。训练标签在2024前完成，2024+为已见历史，跨截止标签隔离。至少3个共同完整训练折，较 M0 的配对中位收益及回撤均不恶化才替代；这是保守工程选择，不声称统计显著。样本不足保留M0，禁止按测试期胜者调整。全市场范围每类前十，分别 research/tradeable/free_redeem；按实际金额限购由配置检查。当前份额优先较低挂牌申购费，但持续费率/赎回费未取得；历史按代码去重仅代理。不能宣称已最优份额。指数/黄金/QDII跟踪差/跟踪误差、主动风格基准、信用评级/持仓需要补齐数据再作为独立候选；本轮不凭空造指标。无历史真实交易状态的结果不能声称可交易历史回放。

## P2 配置
`selection_v7_allocation.py` 使用 OLD7、V4NEW 和新榜单当前候选（当前候选历史回放特别标 CURRENT_RANKED_PROXY）。四个可调整类别独立 simplex 网格，固定305不变，现有四种方案也入候选。默认5个百分点为计算分辨率，可用 --grid 40 重跑验证。所有组合训练期净TWR/MDD、CDaR95、Calmar、Sortino、波动率；无收益/回撤硬门槛。Pareto只用于配置，不替换基金打分。训练前沿上的极值/风险收益比/几何拐点作为描述性代表；测试和连续全窗仅报告。当前候选存在回看选标的，不作为历史真正OOS。测试重新建仓，完整窗连续单独给出；未来另用真实当前持仓脱敏快照，若没有不得声称评估实际持仓。固定305之外其他资产类别可通过新增独立标的扩展，当前代码仅四个新增袖珍（不是全资产连续最优）。禁止把风险调整后收益单次历史最优说成未来最佳。

## P3 因子与估值
`selection_v7_factors.py` 修复原始因子IC与预测IC混用，分别报告原始经济方向、R²和相位覆盖，低样本不直接否决；目前仅探索性，块置信区间/不重叠检验不足时不能晋级。无固定5%/4%筛选。P2内附 valuation direct 候选0/.1/.25/.5 和训练平均逐标的风险敞口最接近的静态候选，报告实际暴露差异及收益、MDD/CDaR、XIRR。不是精确匹配或证明alpha；若差异较大，进一步训练内细化网格匹配。禁止根据测试期选lambda。原止盈止损/波动率管理/频繁卖出再平衡冻结。信用数据不足只预警。

## 复现（本地原始数据）
```bash
python3 -m unittest discover -s tests -p 'test_*.py' -q
python3 scripts/selection_v3_features.py --formations 2020-10-15 2021-04-15 2021-10-15 2022-04-15 2022-10-15 2023-04-15 2023-10-15 2024-04-15 2024-10-15 2025-04-15 2025-10-15 2026-04-15 2026-12-11 --out reports/economic_v7/features --workers 4
python3 scripts/selection_v7_boards.py --feature-dir reports/economic_v7/features --out reports/economic_v7/boards
python3 scripts/selection_v7_factors.py --out reports/economic_v7/factors
python3 scripts/selection_v7_allocation.py --boards reports/economic_v7/boards --out reports/economic_v7/allocation
```
完整测试及回放后输出 REPORT.md，列实际指标、对应基金代码金额、M0与其他规则同折对比、已见历史声明、风险暴露差异、数据阻塞与未完成事项。若运行错误修复并加回归测试；不扩大旧止盈止损网格，不捏造基金经理或历史限额。理论依据沿用 V6，另参考 Morningstar risk-adjusted rating（同类风险调整）、SPIVA persistence、DeMiguel et al 2009 简单组合基准、Chekhlov et al 2005 CDaR。不要把默认网格精度/6月检验/配对折数量声称为数据估计出的最优超参。
