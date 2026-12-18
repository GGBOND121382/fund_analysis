# V9 复现说明

分支：`codex/selection-research-v9-20261217`。所有命令在仓库根目录执行（Python 3.10，依赖 pandas/numpy/scipy）。

## 全量回归测试

```bash
python3 -m unittest discover -s tests -p "test_*.py" -q
# TP1 边界测试单独跑：
python3 -m unittest tests.test_timing_tp1 -v
```

## 阶段1 数据审计

```bash
python3 scripts/v9_data_audit.py
# 输出 reports/selection_research_v9/data_audit.csv
```

## 阶段2 选基基准回测

```bash
python3 scripts/selection_v9_peer_baseline.py \
  --feature-dir reports/economic_v7/features \
  --out reports/selection_research_v9/selection
# 输出 selection_trials.csv / peer_equal_comparison.csv / selection_summary.csv / manifest.json
# 约 8 分钟（13 个形成日 × 15 类 × 多期限）

python3 scripts/selection_v7_boards.py \
  --feature-dir reports/economic_v7/features \
  --out reports/selection_research_v9/selection/boards
# 四期限榜单（category_top10.csv / fused_top10.csv 等）
```

## 阶段3 沪深300 止盈止损重验证

```bash
python3 scripts/timing_v4_recovery.py --assets csi300 \
  --out reports/selection_research_v9/timing_csi300
# 输出 timing_trials.csv / timing_events.csv / timing_parameter_summary.csv / trial_manifest.json
# 注意：fail-closed RF 将序列裁至 2019-01-02（trial_manifest.json 记录 trimmed_from）
```

## 阶段5 组合联合诊断

```bash
python3 scripts/v9_joint.py --out reports/selection_research_v9/joint
# 输出 joint_comparison.csv / joint_events.csv / manifest.json
```

## 最终参数

`reports/selection_research_v9/final_params_v9.json` —— 不启用任何自动止盈止损；305/1500 定投计划不变。
