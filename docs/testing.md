# Offline regression tests

Run from the repository root in a virtual environment.

The [credit tests](../tests/test_credit_causal.py) check paired grant interventions, queue isolation, failed attempts, displacement of later arrivals and the six-step horizon. [Workflow tests](../tests/test_credit_workflow.py) check selection and freeze integrity. [Release tests](../tests/test_credit_release.py) validate the policy grid, frozen thresholds, dashboard and matched prediction diagnostics. See the [replay guide](credit/README.md) for the independent action audit.

The [deadline tests](../tests/test_deadline_learning.py) cover time prices, failed queries, live limits, matched interventions and probability calibration. [Workflow checks](../tests/test_deadline_workflow.py) reject altered freezes and keep the smoke run on development data. The [release tests](../tests/test_deadline_release.py) check model selection, the dashboard and the common support of both query estimators. Follow the [replay guide](deadline/README.md) to audit every UTC allocation, including the budgets before the final arrival.

The [task-return tests](../tests/test_cvar_learning.py) check tail-sensitive backups, two consecutive grants, paid failures, query pricing, missed-alert eligibility and credit reservation. [Workflow tests](../tests/test_cvar_workflow.py) protect the held-out dates. The [archive tests](../tests/test_cvar_release.py) check policy selection, all 240 dashboard comparisons and 300 return diagnostics. See the [offline reproduction guide](cvar/README.md) to replay the full evaluation and independently audit the trajectories.

The [world model tests](../tests/test_world_control.py) branch a shared queue on different grants, verify the effect on planning, and check dual prices and action legality. The [workflow tests](../tests/test_world_benchmark.py) restrict smoke runs to development days. [Archive tests](../tests/test_world_release.py) verify data provenance, the calibration history, 210 dashboard comparisons and 300 forecast records. See the [reproduction steps](world/README.md) for the full offline run and independent source reconstruction.

The [concurrent replay tests](../tests/test_concurrent_env.py) exercise simultaneous requests, refill boundaries, isolation between zones, paid failures and delayed settlement. [Policy tests](../tests/test_concurrent_policy.py) check active queries, no-query alternatives, supervision parity and the effect of reserving a credit. [Release checks](../tests/test_concurrent_release.py) cross-check the frozen inputs, all 120 dashboard comparisons and the arrival-based traffic analysis. The [reproduction guide](concurrent/README.md) includes offline and source reconstruction commands.

The [fleet tests](../tests/test_fleet_policy.py) cover the cost of saving a query for a later ship, failed calls, unused grants, supervision parity and the full-budget fallback. [Panel tests](../tests/test_fleet_prepare.py) and [paired statistics tests](../tests/test_fleet_metrics.py) use synthetic inputs. [Release checks](../tests/test_fleet_release.py) verify the freeze, archived panels, summaries and UI comparisons. See the [fleet reproduction guide](fleet/README.md).

The [risk benchmark tests](../tests/test_risk.py) cover out-of-fold returns, query masking, validation versus online actions, risk constraints and counterfactual budget refunds. [Release tests](../tests/test_risk_release.py) verify the baseline results and all archived UI comparisons. See the [CPU reproduction guide](stream/risk/README.md).

```sh
python -m pip install -r requirements-test.txt
python -m pytest tests -q
```

- [Streaming environment tests](../tests/test_stream_env.py) verify prefix causality, paid failures and delayed settlement. [Planning tests](../tests/test_stream_policy.py) use controlled streams where only a future bulletin or a paid query can resolve uncertainty. [Release checks](../tests/test_stream_release.py) refit the published example policies and cross-check the summary, paired and stability tables. The [reproduction guide](stream/README.md) includes the CPU benchmark.
- [Hybrid routing tests](../tests/test_hybrid.py) check disjoint ships, paid handoffs, the RL ablation, paired resampling and CLI replay. [Horizon tests](../tests/test_horizon.py) cover evidence bounds, failures, recovery and minimum costs. [Result checks](../tests/test_hybrid_results.py) replay all 32 published policy traces, compare the shared short baselines with the previous release and verify the paired tables. See the [CPU reproduction guide](hybrid/README.md).
- [Hierarchical tests](../tests/test_hierarchical_manager.py) check option scope, budget returns, paid failures, evidence privacy and learning different decompositions. The [protocol smoke test](../tests/test_hierarchical_protocol.py) trains on a small disjoint subset and rejects missing or altered traces. [Release checks](../tests/test_noaa_release.py) validate the paired tables and replay the saved NOAA examples. The suite uses only checked-in evidence. [Source reconstruction](hierarchical/DATA.md) is optional.
- An independent CSV reader checks month-by-vessel counts and stopped points for all 40 sampled months. Synthetic data covers time offsets, file merges, invalid rows and crossing north.
- [Multi-tool tests](../tests/test_multitool.py) independently reconstruct six event streams from CSV rows, compare 4,338 scoped calls with the training index and check that every reachable proof at budget three agrees with the full data. They also cover disjoint ships, the single-tool upper bound, replay and the 2020 split. The [experiment guide](multitool/README.md) explains how to regenerate the larger baseline runs.
- AppTest exercises each main page and AIS section with the local TF-IDF index. The largest month passes through the full navigation and injected report callbacks. Tests parse Markdown, DOCX and PDF downloads and invalidate stale reports after an option changes.
- Synthetic tracks cover separate geofence visits, multi-vessel stops and sub-minute voyage endpoints. The batch-based clustering implementation is compared to scikit-learn DBSCAN on four input settings.
- All 13 tools have a successful, JSON-serializable case. Scripted model responses exercise invalid arguments, missing evidence, retry, provider errors and concept answers. Exact vessel-ID retrieval tests include mixed Chinese and numbers.

- Tests replace outdated vessel files in memory, check history boundaries after reload, and withhold answers based on the wrong month. For vessel `18330` the November 2020 count is 74 of 1,880 total observations.
- [Evidence regressions](../tests/test_agent_evidence.py) exercise correct and deliberately inflated counts across all 129 observed vessel-months. They reverse tool order for all 8,256 pairs and check the cited values against grouped CSV counts. A missing field, a mismatched month, or an incomplete matrix must withhold a scalar answer. The suite uses scripted replies, including deliberately false ones, to test the release logic.

The tests send no live model requests. They do not measure model accuracy, embedding quality, map tile availability or first-time semantic model installation. Install `requirements.txt` to exercise the semantic path separately.

Set `VTS_TEST_OUTPUT_DIR` only when you want to keep exported reports for manual inspection.
