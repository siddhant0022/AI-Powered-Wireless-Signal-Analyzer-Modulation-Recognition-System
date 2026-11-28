# Paper baselines

This folder is being built task by task. Current implementation:

- `run_experiment.py` — Task 1 modulation-only runner. It reuses the existing
  trainer and evaluation helpers.
- `run_all.sh` — launches the six Task 1 dataset/seed combinations sequentially,
  each in a fresh Python subprocess.
- `tests/test_run_experiment.py` — tests smoke-data selection, completion
  skipping, and rejection of incomplete runs.
- `tests/test_radioml_split.py` — checks RadioML split counts and verifies the
  training and evaluation loaders read the same stored split IDs.

## Reproduce Task 1

Run one full experiment. The default data and output folders are repo-relative;
the explicit paths below can also point to Kaggle locations:

```powershell
python paper/run_experiment.py --task mod_only --dataset simulated --seed 2026 --data-dir data --out-dir results_paper
```

For RadioML, replace `simulated` with `radioml`. The full recipe is explicitly
set to 100 epochs maximum and patience 15, with Adam (`lr=1e-3`,
`weight_decay=1e-4`), batch size 256, the existing scheduler, and existing
random-phase augmentation. The device is selected automatically.

Run all six Task 1 experiments:

```bash
bash paper/run_all.sh
```

Set `DATA_DIR`, `OUT_DIR`, and/or `PYTHON_BIN` when invoking `run_all.sh` to
override paths or the interpreter. Each call to `run_experiment.py` is a new
subprocess. The wrapper passes the dataset file using `train.py`'s existing
`--data` option and passes the output parent using `--out-dir`; the trainer
does not hardcode `results/` when those options are provided.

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
checkpoint at every accuracy peak. The wrapper records the maximum-validation-
accuracy epoch and evaluates its test accuracy only if that epoch matches
either saved checkpoint; otherwise the metrics document that no such checkpoint
exists. The actual case is determined and recorded for each run.

Only Task 1 is implemented in this stage. Tasks 2–5 and Kaggle notebook cells
will be added in their respective task steps.
