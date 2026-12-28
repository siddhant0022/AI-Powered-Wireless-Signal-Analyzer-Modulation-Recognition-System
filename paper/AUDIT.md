# Phase 1 research and software audit

Historical snapshot before Phase 2. See the [current protocol](README.md) for the revised runner and evaluation rules.

At revision `1a06ebb` the initial working tree was clean. The preceding commits were `da913ce` (prediction device), `b562805` (smoke artifacts), `fe8b19f` (pre-Kaggle checks) and `236cc2d` (anomaly evaluation). This inventory covers project scripts, excluding environments, caches and generated outputs.

## What the evidence supports

| Source | Observation | Scope |
|---|---|---|
| [Simulated summary](../results/simulated_stageA/summary.json) | 57.85% overall, 33.00% below 0 dB | One Stage A run, 6,600 normal frames |
| [RadioML summary](../results/radioml_stageA/summary.json) | 62.28% overall, 32.39% below 0 dB | One Stage A run, 33,000 frames |
| [Narrower CFO](../results/simulated_cfo0001_comparison.md) | 60.94% overall | Separate synthetic data with maximum CFO reduced from 1% to 0.1% |
| [All-task smoke run](../results/smoke_all/eval/eval_summary.md) | 49.67% modulation accuracy, 3.5897 dB SNR MAE and [0.8699 binary ROC-AUC](../results/smoke_all/eval_anomaly/eval_anomaly.md) | Three epochs, no anomaly type held out |
| Reported simulated three-seed means | 59.31% modulation only vs 54.97% all tasks | Difference of −4.34 percentage points. No per-seed dispersion available |
| Reported auxiliary performance | 2.90 dB MAE and 0.936 ROC-AUC | Full configs, histories and metrics absent |

The eight local paper metrics files were under `_smoke/`. The separate `results/smoke_snr` and `results/smoke_all` histories have three epochs each. Exclude all smoke outputs from research tables. Preserve run configs, per-epoch histories, split identity, selected epoch and frozen metrics for 2026, 2027 and 2028. Report mean and sample standard deviation only after verifying all three runs.

## Script inventory

| Script | Current behavior and limits |
|---|---|
| `simulator.py` | Generates 11 modulation families, OFDM and chirp, pulse shaping, carrier offsets, phase, fading, noise and injected faults. |
| `build_dataset.py` | Cleans and normalizes simulated frames, assigns stratified splits and writes NPZ, CSV and JSON. Nondefault CFO produces a separate dataset. |
| `dataset_loader.py` | Reads stored split IDs and applies normal or anomaly filters. Accepts custom archive paths. |
| `validate_and_plot.py` | Runs 12 integrity checks and writes statistics and five plots. Its split-size check counts rows and cannot establish independence of sources. |
| `import_radioml.py` | Converts a trusted RadioML 2016.10A pickle into the shared format. No ground-truth fault or channel labels. |
| `plot_radioml.py` | Plots a +18 dB QPSK training example at module execution. |
| `compare_datasets.py` | Compares spectra and amplitude kurtosis across datasets. No transfer training. |
| `model.py` | Residual MultiTaskCNN, SNR scaling, quality conversion, output adapters and checkpoint loading. Binary anomaly detection and optional five-type logits are separate. |
| `train.py` | Phase augmentation, validation selection, resume and holdout support. Stage A scores test after training. Joint training saves checkpoints for separate evaluation. |
| `snr_metrics.py` | MAE, RMSE, bias, per-SNR errors, modulation by tier and quality confusion. |
| `evaluate_snr.py` | Evaluates a checkpoint on normal known-modulation test frames, compares Stage A and writes metrics, plots and Markdown. |
| `anomaly_metrics.py` | NumPy binary metrics, ROC and precision-recall curves, AUC and F1 or target-recall threshold selection. |
| `evaluate_anomaly.py` | Uses validation thresholds, reports test detection by type and SNR, type confusion and curves. Binary AUC does not measure six-class classification. |
| `aggregate_holdout.py` | Summarizes seen and held-out fault reports. Requires existing evaluations. |
| `compare_results.py` | Builds Stage A summary, SNR curves and class confusion comparisons. |
| `analyze_extra.py` | Runs saved models for low-SNR class and simulated channel breakdowns. |
| `analyze_extra2.py` | Recomputes prediction frequencies, precision and confused pairs. |
| `compare_cfo_results.py` | Compares two checkpoints on their respective archives. No blind estimator. |
| `paper/run_experiment.py` | Seven task presets. One CPU epoch in smoke mode or up to 100 epochs with patience 15. Writes run metadata and metrics and checks completed runs. |
| `paper/run_all.sh` | Launches task and seed subsets as subprocesses. Defaults to 24 runs across both datasets. |
| `paper/make_tables.py` | Normalizes v1 and v2 metrics. No multi-seed summary CSV generation yet. |
| `reproduce.sh` | Phase 1 entry point for local checks, two CPU epochs or three 60-epoch GPU runs on simulated data. Uses fixed trainer defaults without selecting weights. |

## Evaluation boundary

Earlier test-based weight comparisons compromise the independence of the historical test estimate. Reusing that split cannot erase the previous exposure. Disclose it and consider a fresh independent confirmation set for publication.

The legacy paper wrapper invokes Stage A test scoring, predicts again in `_build_metrics` and can score a saved validation-accuracy peak. Joint anomaly evaluation also makes separate normal and full test passes. Every historical sweep candidate emits test metrics. Reserve the 7,741 validation frames for selection, applying the appropriate label masks. For future frozen evaluation, cache one pass on 7,659 test frames and derive modulation and SNR metrics from the 6,600 eligible normal frames. The remaining 1,059 frames are anomalies. Separate experiments are needed for unseen fault types and low-SNR review decisions.

## Verification

Both isolated and owner-environment pytest runs passed all 46 tests with zero skips. The first sandbox run had 20 fixture errors because Windows denied access to the shared pytest temporary folder. The validation script uses a private temporary directory. No test code changed.

The standard seed-2026 archive passed 12 of 12 checks with 36,100 / 7,741 / 7,659 frames. The nine root test modules cover training, model formats, device placement, metrics, evaluation and holdout aggregation. Three paper test modules cover runner behavior, schema compatibility and RadioML split membership. RadioML membership requires the local archive and the optional AUC comparison requires scikit-learn.
