# V8 audit repair — NOT VALIDATED
Base dda7c64e954996562a0e989175ecbf7a09e648a2. Existing V7 reports are frozen historical evidence, not regenerated results. No new parameter is promoted. S0 is a shadow baseline, not advice to change real holdings. The 305 protected normal daily budget stays unchanged; 1500 is a research scenario.

## Changes
- Restore risk-free excess momentum in final batch and daily stepper; pass RF and execution fees/caps explicitly from all three final replay entrypoints. Reject invalid RF, do not replace it with zero in those entrypoints.
- Separate execution settings from TP activation; prevent same-day buy/sell; pause SL release during STOP; debit release schedules by actual fills; retain last mark on consecutive missing dates. Handle proceeds settling after recovery. Research engine receives matching buy/sell and pause changes; equivalence must be retested.
- Daily CLI is blocked by default; explicit --research-only only permits static S0 shadow state, not real trades. No automatic real fill assumptions should be used.
- Historical ranking records k=1,3,10 separately. Current M0 is a frozen descriptive baseline, not an optimal scoring rule. Current-catalog survivorship, classification, cost and outcome gaps remain.
- Allocation reports each grid point's 5%/4% gate in target_gate_all.csv; selects a target representative from training only. Historical proxy pass is NOT live validation. NO_FEASIBLE means within evaluated grid and proxy windows, not mathematical impossibility.
- Include first evaluation session's return in fold stats. V4 archived parameter summary contains NaN with validated=true and lacks fold in event CSV; regenerate, do not treat archived winners as validated.

## Required local rerun (raw cache not in GitHub)
Use new output dirs, never overwrite V7. Before rerunning, run compileall and update/run regression tests. Existing equivalence tests assert V7 semantics and need adaptation to V8 (especially same-day buys, idempotency, RF and settlement). Do not claim passing tests until run.
1. python -m compileall -q fundkit scripts
2. python -m unittest discover -s tests -p 'test_*.py' -q
3. python scripts/selection_v7_boards.py --feature-dir reports/economic_v7/features --out reports/audit_v8/boards
4. python scripts/selection_v7_allocation.py --boards reports/audit_v8/boards --out reports/audit_v8/allocation
5. python scripts/timing_v4_recovery.py --out reports/audit_v8/timing
6. python scripts/csi300_timing_backtest.py --out reports/audit_v8/csi300
7. python scripts/joint_grid_search.py --out reports/audit_v8/joint
8. python scripts/final_system_backtest.py --out reports/audit_v8/final

## Remaining blockers, do not promote
Historical PIT universe and delisted funds; historical metadata/fee/limits and true publication timestamps; all-fund Top1/3/10 benchmark and missing outcome treatment; cross-currency and product ID audit; risk exposure / holdings and duration; real share accounting and settlement calendar; warm start without artificial purchases, daily state reconciliation; multiple nonoverlapping walk-forward folds and forward shadow data. No empirical evidence justifies changing M0 weights or S2 parameters now. Use Carhart 1997 persistence, Moskowitz/Ooi/Pedersen 2012 momentum, Kaminski/Lo 2014 stop loss, DeMiguel et al. 2009 simple allocation benchmark as hypotheses, not numerical parameter proofs. No new search grids.

## Follow-up safeguards
- New tests cover nonzero RF triggering, no same-day purchase, execution caps independent of TP, and missing RF. Daily shadow state cannot reuse V7 state; settlement uses session count in both batch and stepper. This is still a proxy, not actual fund settlement.
- Corrected duplicate CSI300 costs in joint-grid reporting. Foreign-currency-named shares excluded from RMB comparison as a name-based conservative screen, not a complete currency metadata audit.
- Separate frozen train-only representative result from ex-post historical grid coverage. No post-test substitution.
- All tests and new experiments remain UNRUN here; the raw files are not available through this GitHub connection. S1 legacy replay is retained as V7 reference only; changed semantics are intentionally not numerically equivalent.
