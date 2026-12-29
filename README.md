# AI-Powered Wireless Signal Analyzer

**Problem statement**

Given a short baseband I/Q frame of shape (2, 128), how can one system jointly recognize modulation, estimate continuous SNR, diagnose physical-layer faults and use calibrated confidence to abstain when a label is unreliable?

The primary architectural base is the one-dimensional residual CNN for raw I/Q by T. J. O'Shea, T. Roy and T. C. Clancy (2018). The CCLDNN of Z. He and X. Zeng (2024) is the RadioML 2016.10A benchmark reference.

[Independent simulated validation](results_paper/validation_v1/REPORT.md) | [Revised IEEE paper](results_paper/validation_v1/manuscript.pdf) | [Evidence matrix](results_paper/validation_v1/claim_to_evidence_matrix.md)

This project analyzes short wireless I/Q signal frames for modulation recognition, SNR regression and detection of five simulated anomaly types.

It contains:

- a NumPy/SciPy wireless signal simulator;
- an I/Q dataset builder with labels and train/validation/test splits;
- a converter for the RadioML 2016.10A dataset;
- a PyTorch 1D convolutional neural network;
- training, evaluation, visualization, comparison, and test scripts.

## Run SignalScope locally

Use Python 3.11+ and Node 22.12+ in the repository root. Activate the project virtual environment first. Start the API in one terminal.

```bash
python -m pip install -r requirements.txt
uvicorn api.main:app --reload
```

Start the React dashboard in another terminal.

```bash
cd web
npm install && npm run dev
```

Open [SignalScope](http://localhost:5173) or the [interactive API](http://127.0.0.1:8000/docs). Select a demo or upload a single I/Q recording. The [dashboard guide](web/README.md) explains checkpoint selection, calibration and signal checks. When the matching data and Phase 3 configuration are available, run `bash reproduce.sh checks --calibration-dir results_paper/phase3` to compute diagnostic thresholds before starting the API. Run `python -m api.benchmark` for warm CPU latency.

## Verified 60-epoch study

Seeds 2026, 2027 and 2028 used fixed splits. Entries show mean ± sample standard deviation. The API selects the calibrated all-heads reference with the highest validation score, seed 2026 at epoch 58. Weights and dataset archives are ignored by Git. A clone without any weights runs in initialized preview mode.

| Test measure | Result |
|---|---:|
| Simulated modulation, 6,600 normals | 54.83333 ± 0.53160% |
| SNR MAE | 3.14733 ± 0.27049 dB |
| Binary ROC-AUC / F1 | 0.94010 ± 0.00235 / 0.73614 ± 0.00563 |
| Five-type accuracy on 1,059 anomalies | 81.39754 ± 0.24983% |
| RadioML, two heads | 62.67677 ± 0.19895% |
| Accuracy on accepted normals | 91.06372 ± 0.42079% |
| Normal coverage | 44.27778 ± 1.00382% |

Each seed met the 90% accepted-accuracy target on simulated normal single frames. The confidence gate alone sent 86.20780 ± 1.08634% of sub-0 dB frames and 80.95688 ± 0.42580% of anomalies to review. The dashboard gives fault rules priority. Its multi-window decisions have no separate coverage guarantee.

| Warm CPU analysis | Median (ms) | P95 (ms) | Max (ms) |
|---|---:|---:|---:|
| 1 | 10.306 | 13.144 | 14.495 |
| 100 | 68.756 | 81.552 | 83.828 |

Times are per request for 1 or 100 frames with 20 dropout draws over ten calls, excluding startup, parsing and HTTP. See the [benchmark](results_paper/phase2/cpu_benchmark.json) and [eight demo responses](results_paper/phase3/service.json).

- [IEEE manuscript](paper/manuscript.pdf) · [Markdown](paper/manuscript.md) · [Defense guide](paper/VIVA_QA.md)
- [Full precision by seed](results_paper/phase3/publication_metrics.csv) · [E1–E6 summary](results_paper/phase2/summary.csv) · [Paired ablations](results_paper/phase2/E5_ablation.csv) · [Channel and CFO figure](results_paper/phase2/figures/E6_sensitivity.png)
- [Calibration](results_paper/phase3/metrics.csv) · [Routing](results_paper/phase3/routing.csv) · [Windows](results_paper/phase3/windows.csv) · [Seed 2026 reliability](results_paper/phase3/s2026/reliability.png) · [Signal examples](plots/02_modulation_gallery.png)

## Simple overview

**What does the project receive?**

Each signal frame is represented by 128 complex samples. The project stores these samples as a real array with shape `(2, 128)`:

- row 0: in-phase component (I);
- row 1: quadrature component (Q).

**What does the project predict?**

One of these 11 modulations:

`BPSK`, `QPSK`, `8PSK`, `QAM16`, `QAM64`, `PAM4`, `GFSK`, `CPFSK`, `WBFM`, `AM-DSB`, `AM-SSB`

**What has been done?**

1. Generated and labeled a simulated wireless dataset.
2. Converted and normalized the RadioML 2016.10A dataset.
3. Added cleaning, validation, metadata, and split logic.
4. Built and trained a 1D CNN.
5. Evaluated the model on each SNR level and as an overall test set.
6. Compared the simulated and RadioML datasets.
7. Tested a lower-carrier-frequency-offset experiment.
8. Saved trained checkpoints, metrics, graphs, and reports.

Stage A excludes anomalies. Use `--use-snr` for joint regression or `--use-anomaly --use-anomaly-type` for all simulated tasks.

## End-to-end workflow

```text
Signal source
  - Python simulator
  - RadioML 2016.10A pickle

          |
          v

Dataset preparation
  - Generate or import frames
  - Remove invalid frames
  - Normalize I/Q power
  - Add modulation, SNR, channel, anomaly, and quality labels
  - Split into train / validation / test

          |
          v

Data checking
  - Verify shapes and values
  - Check class balance
  - Plot distributions and example signals

          |
          v

Training
  - Load normal frames for Stage A or include anomalies in anomaly mode
  - Apply random phase rotation
  - Train the CNN
  - Default Stage A: select by validation cross-entropy, then evaluate the test set
  - Joint SNR mode: select by combined validation modulation accuracy and SNR error

          |
          v

Results
  - Overall accuracy
  - Accuracy at every SNR
  - Accuracy for low and high SNR groups
  - Confusion matrix
  - Checkpoint and training history
```

## Project structure

```text
.
├── simulator.py                 Generate modulation frames and channel effects
├── build_dataset.py             Build, clean, label, and split simulated data
├── import_radioml.py            Convert RadioML 2016.10A to NPZ
├── dataset_loader.py            Simple interface for loading datasets
├── validate_and_plot.py         Validate data and create dataset plots
├── compare_datasets.py          Compare RadioML and simulated signals
├── model.py                     Residual CNN with optional SNR and anomaly outputs
├── train.py                     Train Stage A or joint models
├── compare_results.py           Compare saved Stage A runs
├── analyze_extra.py             Create extra low-SNR and class reports
├── analyze_extra2.py            Create prediction-distribution reports
├── compare_cfo_results.py       Compare normal and lower-CFO simulated runs
├── tests/test_stageA.py         Model and split tests
├── data/                        Datasets, labels, metadata, and comparisons
├── plots/                       Dataset and signal-analysis graphs
└── results/                     Metrics, reports, graphs and local checkpoints
```

## Dataset details

### Simulated dataset

The default simulated dataset is `data/signal_dataset.npz`.

It contains:

- 51,500 total frames;
- 44,000 normal modulation frames;
- 7,500 anomaly frames;
- 11 modulations;
- 20 SNR levels from -20 dB through +18 dB;
- AWGN and 3-tap Rayleigh fading channels;
- a stratified split with 36,100 train, 7,741 validation and 7,659 test frames (seed 2026).

The normal frames are balanced across 11 modulations, 20 SNR values, and 2 channels.

Anomaly types are:

- `jamming_tone`
- `clipping`
- `impulsive_noise`
- `unknown_ofdm`
- `unknown_chirp`

### RadioML dataset

`data/radioml_2016a.npz` is a normalized copy of RadioML 2016.10A in the format used by this project.

It contains:

- 220,000 frames;
- 154,000 training frames;
- 33,000 validation frames;
- 33,000 test frames;
- the same 11 modulations and SNR range used in the project.

RadioML's original channel and anomaly labels are not present. The project loader therefore marks RadioML channel data as unavailable and all frames as non-anomaly.

### Dataset fields

| Field | Type | Meaning |
|---|---|---|
| `X` | float32 array | I/Q frames with shape `(N, 2, 128)` |
| `mod` | int16 array | Modulation ID, 0 to 10; `-1` means unknown |
| `snr` | int16 array | SNR in dB |
| `split` | int8 array | `0` train, `1` validation, `2` test |
| `channel` | int8 array | `0` AWGN, `1` fading, `-1` unavailable |
| `anomaly` | int8 array | `0` normal, `1` anomaly |
| `anomaly_type` | int8 array | None or one of five anomaly types |
| `quality` | int8 array | `0` poor, `1` fair, `2` good |

Quality is derived from SNR:

- poor: SNR below 0 dB;
- fair: SNR from 0 dB through 9 dB;
- good: SNR of 10 dB or above.

## How the CNN works

The production MultiTaskCNN has 229,522 parameters. A residual 1D encoder accepts two channels of 128 samples. Four heads predict modulation, SNR, binary anomaly status and conditional fault type. The [paper protocol](paper/README.md) details the validation score, loss masking and frozen test evaluation. Standalone Stage A training remains available for modulation-only experiments.

## Setup

These steps are for Windows PowerShell and assume Git and Python are installed.

```powershell
cd C:\path\to\AI-Powered-Wireless-Signal-Analyzer-Modulation-Recognition-System

py -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dependencies:

- NumPy
- SciPy
- Matplotlib
- PyTorch
- pytest

A CUDA GPU is optional. PyTorch uses it automatically when available and otherwise uses CPU.

If PowerShell does not allow environment activation, use the environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The large RadioML source pickle and converted RadioML dataset are kept out of GitHub because each exceeds GitHub's regular-file size limit. They remain on the current machine. To create the simulated dataset, run `python build_dataset.py`. To use RadioML, place `RML2016.10a_dict.pkl` in `data/` and run the importer described below. Generated reports and results remain available in the repository.

## Quick start

Build the standard archive on a fresh clone. NPZ datasets and PT checkpoints are local files. The Bash validation command builds a missing archive automatically, checks the data without regenerating plots and runs pytest.

```bash
bash reproduce.sh validate
# After importing RadioML, run the three-seed CPU check.
bash reproduce.sh smoke --epochs 2 --seeds 2026 2027 2028
```

On Kaggle, enable a T4 or P100, install requirements in the project directory and mount both `signal_dataset.npz` and `radioml_2016a.npz` under `/kaggle/input/my-datasets/`.

```bash
python -m pip install -r requirements.txt
DATA_DIR=/kaggle/input/my-datasets bash reproduce.sh kaggle --epochs 60 --seeds 2026 2027 2028
```

The [E1-E6 suite](paper/README.md) compares simulated, RadioML and mixed training, blind CFO correction, spectral features and task ablations. The smoke mode samples 512 training rows per source and retains full validation and test splits. The full GPU study fits 60 models across three seeds, including a 12-pair validation sweep. See `results_paper/_smoke/phase2/` locally or `/kaggle/working/results_paper/phase2/` on Kaggle. Each study requires a fresh output root. Set `OUT_DIR` to change it and `PYTHON_BIN` to select the interpreter. Use `--validation-only` to stop before test evaluation.

PowerShell alternative for dataset generation and plots on a fresh clone:

```powershell
python build_dataset.py --seed 2026
python validate_and_plot.py
python dataset_loader.py
```

`validate_and_plot.py` writes validation statistics and plots. `dataset_loader.py` prints split and anomaly counts.

The Phase 1 audit passed 12 dataset checks. Phase 2 adds regression tests for frozen evaluation, validation-only selection, spectral features and blind CFO correction. Run the tests with:

```powershell
pytest -q
```

## Loading data in Python

```python
from dataset_loader import load_dataset

# Simulated training data
train = load_dataset("train")

X = train["X"]            # (N, 2, 128)
mod = train["mod"]        # modulation IDs
snr = train["snr"]        # SNR in dB

# RadioML test data
radio_test = load_dataset("test", dataset="radioml")

# Simulated normal frames only
normal_train = load_dataset("train", normal_only=True)

# Simulated anomaly frames only
anomalies = load_dataset("all", anomalies_only=True)
```

Supported split names are `train`, `val`, `test`, and `all`.

## Rebuild the simulated dataset

The normal command creates the default dataset:

```powershell
python build_dataset.py
```

Useful options:

```powershell
python build_dataset.py --per-cell 100
python build_dataset.py --per-cell 500 --seed 7
python build_dataset.py --cfo-max 0.001 --seed 2026
```

The default output files are:

- `data/signal_dataset.npz`
- `data/labels.csv`
- `data/dataset_info.json`

A CFO value other than `0.01` creates separate `signal_dataset_cfo...` files so the default dataset is not overwritten.

## Import RadioML

Place the original `RML2016.10a_dict.pkl` in `data/` or use its path:

```powershell
python import_radioml.py data\RML2016.10a_dict.pkl
```

This writes:

- `data/radioml_2016a.npz`
- `data/radioml_info.json`

## Compare datasets

```powershell
python compare_datasets.py
```

This writes `data/comparison.json` and refreshes plots in `plots/`.

## Standalone training and historical evaluation

Use the [paper suite](paper/README.md) for research comparisons. The standalone commands below retain the historical post-training Stage A evaluation. Keep them separate from the frozen paper workflow. Optional `--cfo-compensate`, `--use-fft` and `--plain` settings are stored in new checkpoints.

### Train Stage A

The trainer defaults to the converted RadioML dataset.

Quick simulated smoke test:

```powershell
python train.py --dataset simulated --data data\signal_dataset.npz --epochs 1 --seed 2026 --tag smoke
```

Historical single-run simulated recipe:

```powershell
python train.py --dataset simulated --data data\signal_dataset.npz --epochs 20 --seed 2026 --tag simulated_stageA
```

Historical single-run RadioML recipe:

```powershell
python train.py --data data\radioml_2016a.npz --epochs 20 --seed 2026 --tag radioml_stageA
```

Joint modulation and SNR training:

```powershell
python train.py --dataset simulated --use-snr --epochs 60 --run-name simulated_snr
python train.py --dataset radioml --use-snr --epochs 60 --run-name radioml_snr
```

The joint model selects checkpoints using
`val_mod_acc - 0.5 * val_snr_mae_db / 20`. Use `--resume` with the same run name
to continue from its `last.pt`; the requested `--epochs` is the final epoch number.
The SNR regression loss uses SmoothL1 with `--snr-loss-beta` (default `1.0`).
Runs save `best.pt`, `last.pt`, `history.csv`, and `config.json` under
`results/<run-name>/`. The default modulation-only path retains validation
cross-entropy checkpoint selection and its Stage A test evaluation.

Joint modulation, SNR, and anomaly training uses only the simulated dataset:

```powershell
python train.py --dataset simulated --use-anomaly --use-anomaly-type --epochs 60 --run-name simulated_all_heads
```

The anomaly checkpoint score is
`val_mod_acc - 0.5 * val_snr_mae_db / 20 + val_anomaly_f1`. To hold an anomaly
type out of training and validation for a later unseen-type evaluation, use:

```powershell
python train.py --dataset simulated --use-anomaly --use-anomaly-type --holdout-anomaly-type unknown_ofdm --epochs 60 --run-name holdout_unknown_ofdm
python train.py --dataset simulated --use-anomaly --use-anomaly-type --holdout-anomaly-type unknown_chirp --epochs 60 --run-name holdout_unknown_chirp
python train.py --dataset simulated --use-anomaly --use-anomaly-type --holdout-anomaly-type jamming_tone --epochs 60 --run-name holdout_jamming_tone
```

Evaluate a joint model on the held-out test split:

```powershell
python evaluate_snr.py --run-name simulated_snr --dataset simulated
python evaluate_snr.py --run-name radioml_snr --dataset radioml
```

Evaluation reports and 300-dpi plots are written to
`results/<run-name>/eval/`. The evaluator alone loads the test split for joint
modulation/SNR runs; it also reports the change in modulation accuracy against
the recorded Stage A baseline.

Evaluate anomaly detection and aggregate the three requested holdout runs:

```powershell
python evaluate_anomaly.py --run-name simulated_all_heads
python evaluate_anomaly.py --run-name holdout_unknown_ofdm
python evaluate_anomaly.py --run-name holdout_unknown_chirp
python evaluate_anomaly.py --run-name holdout_jamming_tone
python aggregate_holdout.py
```

Anomaly reports and plots are written under
`results/<run-name>/eval_anomaly/`; aggregate seen/unseen results are written to
`results/holdout_aggregate.md`. Validation selects both the maximum-F1 threshold
and the 95%-recall threshold. Report tables use the maximum-F1 threshold.

View all trainer options:

```powershell
python train.py --help
```

Each Stage A run is saved in `results/<tag>/` and normally contains:

- `best_model.pt`: saved model weights;
- `history.json`: loss and accuracy by epoch;
- `train_log.txt`: console training output;
- `summary.json`: overall and SNR-group metrics;
- `accuracy_vs_snr.csv` and `.png`;
- `loss_curve.png`;
- `confusion_matrix_snr_ge_10.png`.

Choose a new `--tag` when creating a run that should keep separate output.

## Create reports and plots

```powershell
python validate_and_plot.py
python compare_datasets.py
python compare_results.py
python analyze_extra.py
python analyze_extra2.py
pytest -q
```

Some analysis scripts rerun test inference and require local checkpoints. Keep these historical diagnostics separate from final evaluation. They do not retrain the model.

## Repeat the lower-CFO experiment

This changes the generated benchmark. It does not estimate or compensate CFO on the original test frames. The default CFO maximum is `0.01` of the sample rate. The experiment uses `0.001`.

```powershell
python build_dataset.py --cfo-max 0.001 --seed 2026

python train.py --dataset simulated --data data\signal_dataset_cfo0001.npz --epochs 20 --seed 2026 --tag simulated_cfo0001

python compare_cfo_results.py
```

This writes:

- `data/signal_dataset_cfo0001.npz`
- `data/signal_dataset_cfo0001_info.json`
- `data/signal_dataset_cfo0001_labels.csv`
- `results/simulated_cfo0001_comparison.md`
- `results/simulated_cfo0001_accuracy_vs_snr.png`

## Common questions

### Do I need an SDR or radio hardware?

No. The included simulator creates synthetic baseband signals in NumPy. RadioML can also be used when the local pickle file is available.

### Is GNU Radio required?

No. GNU Radio is an inspiration for the signal-chain structure, but the current project is implemented in Python and SciPy.

### What is an I/Q frame?

I is the in-phase component and Q is the quadrature component of a complex wireless signal. They are stored as two 128-value rows.

### What is SNR?

SNR is signal-to-noise ratio, measured in dB. Higher values contain less relative noise.

### What is CFO?

CFO is carrier-frequency offset. It represents a frequency difference between the transmitted signal and receiver carrier. The lower-CFO experiment reduces the maximum synthetic offset.

### Why can the model perform better at high SNR?

At high SNR, noise has less effect, so modulation patterns are easier to separate.

### What is a test split?

The test split contains frames held out during training. It provides the final, unseen accuracy estimate after validation selects the checkpoint.

### Why is the test split evaluated only after training?

This prevents the test set from influencing checkpoint selection and gives a more honest final estimate.

### Does this project detect anomalies?

Yes. The optional simulated anomaly mode detects faults and can classify five types. Generalization to arbitrary unseen signals remains unproven.

### Can the project estimate SNR?

Yes. Use `train.py --dataset simulated --use-snr` or
`train.py --dataset radioml --use-snr` to train the optional SNR head jointly
with modulation classification. The default Stage A run remains modulation-only.

### Can I change the number of training epochs?

Yes. Use `--epochs`. The default is 60, while the included recorded runs used 20 epochs.

### Can I use CPU instead of GPU?

Yes. CPU is supported and is used automatically if CUDA is unavailable.

## Limitations

Simulated accuracy below 0 dB was 29.10101 ± 0.15252%. Fourth-power correction lowered accuracy across every CFO bin. The two-head simulated model reached 40.52626 ± 1.66244% on RadioML. Neither source establishes over-the-air performance. The [historical audit](paper/AUDIT.md) records earlier test exposure. Phase 2 did not log SNR RMSE. Temperature scaling improved mean deterministic ECE slightly but worsened mean MC ECE. See the [full results](paper/manuscript.md).
