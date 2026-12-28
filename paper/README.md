# Paper baselines

## Scope of the existing recipes

The reported simulated three-seed means are 59.31% for modulation only and 54.97% for all tasks. Full run artifacts are absent. See the [audit](AUDIT.md) for evidence and test-set limitations.

The commands below document legacy behavior. Each candidate receives test metrics, so using the sweep to select weights leaks test information. Stage A also evaluates during training completion and again in the wrapper, which can score a saved peak-accuracy checkpoint. Use [reproduce.sh](../reproduce.sh) for validation and training without model testing. The legacy wrapper fixes full runs at 100 epochs maximum and smoke runs at one epoch.

## Components

- `run_experiment.py` — Task 1 and Task 2 runner. Training is delegated to the
  existing `train.py`; test metrics use the existing SNR/anomaly evaluation
  helpers.
- `run_all.sh` — launches runs in the required order, each in a fresh Python
  subprocess, with task/seed subset selection.
- `make_tables.py` — `load_metrics(path)` normalizes schema-v1/v2 metric JSON
  for future table generation.
- `tests/test_run_experiment.py` — tests smoke-data selection, completion
  skipping, rejection of incomplete runs, task weights, and anomaly smoke data.
- `tests/test_make_tables.py` — tests metrics schema normalization.
- `tests/test_radioml_split.py` — checks RadioML split counts and verifies the
  training and evaluation loaders read the same stored split IDs.

## Task 1: modulation-only

Run one full experiment. The default data and output folders are repo-relative;
the explicit paths below can also point to Kaggle locations:

```powershell
python paper/run_experiment.py --task mod_only --dataset simulated --seed 2026 --data-dir data --out-dir results_paper
```

For RadioML, replace `simulated` with `radioml`. The full recipe is explicitly
set to 100 epochs maximum and patience 15, with Adam (`lr=1e-3`,
`weight_decay=1e-4`), batch size 256, the existing scheduler, and existing
random-phase augmentation. The device is selected automatically.

Run every configured task and seed:

```bash
bash paper/run_all.sh
```

Select a subset of tasks/seeds and paths:

```bash
bash paper/run_all.sh --tasks radioml_snr,sim_snr_only --seeds 2026,2027,2028 --data-dir /kaggle/input/my-datasets --out-dir /kaggle/working/results_paper
```

By default, tasks run in this order: `mod_only`, `radioml_snr`,
`sim_snr_only`, `sim_snr_lambda_0p5`, `sim_snr_lambda_1`,
`sim_snr_lambda_2`, `sim_all_tuned`. `mod_only` runs on both datasets; other
tasks use their configured dataset. Each run is a new subprocess. For default
seeds 2026/2027/2028, run folders are:

```text
mod_only_sim_s2026, mod_only_sim_s2027, mod_only_sim_s2028
mod_only_radioml_s2026, mod_only_radioml_s2027, mod_only_radioml_s2028
radioml_snr_s2026, radioml_snr_s2027, radioml_snr_s2028
sim_snr_only_s2026, sim_snr_only_s2027, sim_snr_only_s2028
sim_snr_lambda_0p5_s2026, sim_snr_lambda_0p5_s2027, sim_snr_lambda_0p5_s2028
sim_snr_lambda_1_s2026, sim_snr_lambda_1_s2027, sim_snr_lambda_1_s2028
sim_snr_lambda_2_s2026, sim_snr_lambda_2_s2027, sim_snr_lambda_2_s2028
sim_all_tuned_s2026, sim_all_tuned_s2027, sim_all_tuned_s2028
```

Each run skips only when its metrics file exists, is marked completed, and
matches task, dataset, and seed. This also supports existing schema-v1
`mod_only` metrics without requiring newer configuration fields. Git accepts JSON, YAML, CSV and publication figures under `results_paper/`. NPZ and PT files stay local.

Smoke tests always write to a unique folder under `results_paper/_smoke/`, run
on CPU for one epoch, print `SMOKE`, and sample exactly 512 eligible training
frames plus at most 512 eligible validation and test frames from the existing
split assignments. They are never resume-skipped and are separate from paper
metrics.

```powershell
python paper/run_experiment.py --task mod_only --dataset simulated --seed 2026 --smoke --data-dir data --out-dir results_paper
python paper/run_experiment.py --task mod_only --dataset radioml --seed 2026 --smoke --data-dir data --out-dir results_paper
```

## Data and split details

The RadioML archive is `data/radioml_2016a.npz`, created by
`import_radioml.py`; it stores split IDs 0/1/2 for train/validation/test and
has 154,000/33,000/33,000 frames. `train.load_training_splits` and
`train.load_test_split` use those stored IDs. Evaluation through
`dataset_loader.load_dataset` reads the same archive and IDs. Stage A and
`radioml_snr` use this same loader code path; the existing checkout has a
RadioML Stage A result but no saved `radioml_snr` run to inspect independently.
The split test checks the archive counts and exact arrays returned by the
training and evaluation loaders.

`train.py` accepts a custom dataset file through `--data` and a custom output
directory through `--out-dir`. The data loader accepts `path=...`; its default
is repo-relative `data/`. The `import_radioml.py` converter writes to that
repository `data/` directory, so externally stored Kaggle archives should be
passed through `--data-dir`.

The saved history includes per-epoch validation accuracy. The existing trainer
retains `best.pt` (minimum validation loss) and `last.pt` (final epoch), not a
checkpoint at every accuracy peak. The wrapper records the peak epoch and its
test accuracy only if that epoch matches a saved checkpoint.

## Task 2: multi-task runs

For joint tasks, the trainer has no command-line option for choosing a checkpoint selection
criterion. Its SNR-head-only score is hardcoded as
`val_mod_acc - 0.5 * val_snr_mae_db / 20`; the anomaly-head score adds
`val_anomaly_f1` (at threshold 0.5). The wrapper records the rule, best epoch,
and best score. It also records the highest validation modulation-accuracy
epoch and whether it is `best.pt`; it does not evaluate a non-best checkpoint
on the test set.

Experiment configurations:

- `radioml_snr`: RadioML modulation + SNR, legacy `lambda_snr=5`,
  `beta=0.1`.
- `sim_snr_only` (A): simulated modulation + SNR, `lambda_snr=5`, `beta=0.1`.
- `sim_snr_lambda_0p5`, `sim_snr_lambda_1`, `sim_snr_lambda_2` (C): simulated
  SNR-head-only sweep at `lambda_snr=0.5/1/2`, each with `beta=0.1`.
- `sim_all_tuned` (B): simulated modulation + SNR + anomaly + anomaly-type,
  `lambda_snr=5`, `beta=0.1`; anomaly/type loss weights retain trainer defaults
  `lambda_anom=0.5` and `lambda_type=1`.

Run one full experiment:

```powershell
python paper/run_experiment.py --task radioml_snr --dataset radioml --seed 2026 --data-dir data --out-dir results_paper
python paper/run_experiment.py --task sim_snr_only --dataset simulated --seed 2026 --data-dir data --out-dir results_paper
python paper/run_experiment.py --task sim_all_tuned --dataset simulated --seed 2026 --data-dir data --out-dir results_paper
python paper/run_experiment.py --task sim_snr_lambda_0p5 --dataset simulated --seed 2026 --data-dir data --out-dir results_paper
```

All full runs use seeds 2026, 2027, and 2028, max 100 epochs and patience 15. `run_all.sh` runs
the six Task 1 experiments first, then `radioml_snr`, A, the three C sweep
values, and B. Every run is a new process; completed runs are skipped only if
their `metrics.json` contains `"completed": true`.

Smoke tests (CPU, one epoch) for A, B, and each C sweep value:

```powershell
python paper/run_experiment.py --task sim_snr_only --dataset simulated --seed 2026 --smoke --data-dir data --out-dir results_paper
python paper/run_experiment.py --task sim_all_tuned --dataset simulated --seed 2026 --smoke --data-dir data --out-dir results_paper
python paper/run_experiment.py --task sim_snr_lambda_0p5 --dataset simulated --seed 2026 --smoke --data-dir data --out-dir results_paper
python paper/run_experiment.py --task sim_snr_lambda_1 --dataset simulated --seed 2026 --smoke --data-dir data --out-dir results_paper
python paper/run_experiment.py --task sim_snr_lambda_2 --dataset simulated --seed 2026 --smoke --data-dir data --out-dir results_paper
python paper/run_experiment.py --task radioml_snr --dataset radioml --seed 2026 --smoke --data-dir data --out-dir results_paper
```

Metrics are calculated from the selected `best.pt` checkpoint. SNR, quality,
and modulation statistics use `evaluate_snr._compute_metrics`. For B, anomaly
thresholds are selected on validation by the existing max-F1 helper, then
`evaluate_anomaly._compute_test_metrics` evaluates the held-out test split.
No existing evaluator or trainer source is modified.

Metrics schema v2 adds `schema_version`, uses `task` exactly as supplied on the
command line, and stores checkpoint selection and validation-accuracy peak
information. `make_tables.load_metrics(path)` normalizes v1 metrics
(`checkpoint_selection_rule` and `validation_accuracy_max`) to the v2 field
layout.
