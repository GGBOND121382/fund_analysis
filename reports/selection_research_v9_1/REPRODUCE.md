# V9.1 复跑命令

在仓库根目录、分支 `codex/selection-research-v9-20261217` 下执行。

## 0. 数据依赖（已提交，通常无需重跑）

`data/factors/rf_chinabond_1y_2011_2018.csv`：中债国债收益率曲线 1Y/10Y，2011-01-04~2018-12-31，2002 个真实观测（列：date,y1,y10，小数）。如需重抓：

```python
import akshare as ak, pandas as pd, time
out = []
for year in range(2011, 2019):
    df = ak.bond_china_yield(start_date=f"{year}0101", end_date=f"{year}1231")
    out.append(df[df['曲线名称'] == '中债国债收益率曲线'].copy())
    time.sleep(1)
r = pd.concat(out, ignore_index=True)
# 取 日期 / 1年 / 10年 三列，转为小数，存为 date,y1,y10
```

其余数据沿用仓库既有缓存：`data/nav/110020.csv`、`data/all_funds/total_return/110020.csv`、`data/long_dca/factors_augmented.csv`（ERP）、`data/factors/daily.csv`、`reports/selection_parameter_v3/caps_asof.csv`。

## 1. 单资产：127 组冻结网格 + 内外层验收 + stage2 恢复参数

```bash
python3 scripts/timing_v9_csi300_rerun.py --out reports/selection_research_v9_1/timing_csi300
```

产出：`timing_trials.csv`、`timing_events.csv`、`acceptance.csv`、`outer_evaluation.csv`、`defensive_tiers.csv`、`risk_worse.csv`、`stage2_trials.csv`、`stage2_acceptance.csv`、`tp1_weekly_log.csv`、`frozen_params.json`、`manifest.json`。

## 2. 组合层：冻结参数（哈希校验）四策略 × 三窗口 × 双倍费用

```bash
python3 scripts/v9_1_joint.py --out reports/selection_research_v9_1/joint
```

产出：`joint_comparison.csv`、`joint_events.csv`、`manifest.json`。
若 `frozen_params.json` 的 grid_sha 与当前网格定义不一致，脚本拒绝运行（防呆）。

## 3. 回归测试

```bash
python3 -m unittest discover -s tests -p "test_*.py" -q
# 基线 383 项，应全部 OK
```

TP1 专项（含完整/分段回放分位数一致性）：

```bash
python3 -m unittest tests.test_timing_tp1 -v
```

## 4. 参考时长

4 核 CPU：步骤 1 约 40 分钟，步骤 2 约 2 分钟，步骤 3 约 80 秒。
