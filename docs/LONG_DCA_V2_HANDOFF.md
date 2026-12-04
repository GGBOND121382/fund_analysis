# Long DCA v2 — 修复及补充实验说明

从 KimiCode 实际缓存提交 9b18090 出发。不改全市场排名，不重新选基，不调整参数寻找历史最优。v1 报告保留原样。

## 数据和模型
- strict: 原始因子组合。原 M2–M8 仍可能因 PB/海外估值缺失阻断。旧 CPI 代理存在发布日期对齐错误，若复跑 strict，须重采该序列（collect_long_dca_factors.py 已修复）。
- core: 明确预定的简化模型。国内权益价值仅 ERP；海外价值/盈利和黄金实际利率维度主动省略，海外使用各自真实人民币 NAV 的动量，黄金 E 使用 DXY，债券价值、宏观、信用风险仍按原式。不是缺失值填零。只有显式启用的维度必须完整。普通估值止盈只适用于有 V/M 的资产；其他资产仍可执行类别超配再平衡及组合级风险控制。海外不做单资产卖出止损。
- us_proxy: 在 core 上增加 S&P500 真实历史月度 PE、EPS YoY 作为三个美国权益单元的共同市场估值/盈利信号；不声称是 NDX/SPEW 自身 PE。使用 DQYDJ Shiller 月度表或 DataHub CSV 作为来源，四个月披露延迟、月度分位至少24个此前观测，明确 PROXY。不能保证小误差，必须与 core 比较。输入没有该数据则阻断此版本。
- us_tips: 在 us_proxy 上加入 FRED DFII10 真正的美国10年期实际利率序列（黄金机会成本及变化、纳指利率变化），T+2披露代理；不使用旧 CPI 代理。
- core/us_proxy/us_tips：基金不足252日但有63、126日窗口时暂用两个已存在的动量窗口，记入 short_momentum_sleeve_days；达到252日后使用完整三窗口。严格版仍要求253个历史价格。全程以已公布数据计算。
- I_M/I_V/I_E/I_P/I_R：独立动量、价值、宏观、仓位上限再平衡、组合风险实验，不要求前序模块成功。I_P 只有超配再平衡，不含需估值与趋势的普通止盈。
- 风险系数现在乘到按缺口得出的正常动态申购金额，系数为0.5的单元不在残余资金二次分配中；保留用户原305元计划（组合风控或同标的卖出时可覆盖）。

## 资产配置及限购
A–F 使用上一轮明确提出的六种配置，类别内保持 B 方案相对权重；战略类别区间以各方案权重为中心±10pp（黄金±5pp）。
- capped：现有海外限购静态假设、余款保留现金。
- uncapped：理论不限购，不是实际可交易状态。
- bond_spill：仅将海外限购所致未分配的资金转入短期政金债和短债，避免买入已触发卖出或风险降档资产。不侵占组合风控要求的现金储备。该场景允许债券仓位因替代现金而高于战略权重，须报告实际仓位。
- 保留固定305元内含于预算；在低权重情景其承诺有可能超过目标，属真实约束，需报告差异。

## 可复现命令
数据来自当前已推送的 data/long_dca/{nav,factors,calendar,rf}.csv，不必重跑全市场。
```bash
git pull --ff-only
python -m unittest discover -s tests -p test_long_dca.py -v
python scripts/run_long_dca.py --allow-proxy --profile core --starts 2024-04-15 2025-01-02 2026-01-05 --end 2026-11-27 --models M0 M1 M2 M3 M4 M5 M6 M7 M8 I_M I_V I_E I_P I_R --output reports/long_dca_v2/core
python scripts/run_long_dca.py --allow-proxy --profile core --starts 2024-04-15 2025-01-02 2026-01-05 --end 2026-11-27 --models M0 --allocations A B C D E F --cap-modes capped uncapped bond_spill --output reports/long_dca_v2/allocations
python -m pip install lxml
python scripts/augment_long_dca_factors.py
python scripts/run_long_dca.py --allow-proxy --profile us_proxy --factor-file factors_augmented.csv --starts 2024-04-15 2025-01-02 2026-01-05 --end 2026-11-27 --models M2 M4 M7 M8 --output reports/long_dca_v2/us_proxy
python scripts/run_long_dca.py --allow-proxy --profile us_tips --factor-file factors_augmented.csv --starts 2024-04-15 2025-01-02 2026-01-05 --end 2026-11-27 --models M4 M8 --output reports/long_dca_v2/us_tips
```
若外部访问失败，采集脚本记录具体错误，支持 --us-csv（date,price,eps）及 --tips-csv（FRED CSV）作为真实手动数据入口。不把空结果当0，不虚构近似数据。
GitHub Actions long-dca-v2.yml 已提供真实缓存并行实验。结果必须根据 summary.csv、audit.json 和 wealth/trades 文件核查。比较同窗口同现金流；特别关注 XIRR、单位化收益、MDD、实际仓位、闲置现金、止盈止损实际成交次数及风险状态是否真正触发。资产类别目标配置的研究窗口不足3年，仍属事后固定标的回溯。
