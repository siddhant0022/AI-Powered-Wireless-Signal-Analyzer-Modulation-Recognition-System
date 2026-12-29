# Uncertainty-Aware Multi-Task Learning for Wireless Signal Diagnosis: Selective Recognition, Anomaly Detection, and Cross-Dataset Generalization

**Problem statement**

Given a short baseband I/Q frame of shape (2, 128), how can one system jointly recognize modulation, estimate continuous SNR, diagnose physical-layer faults and use calibrated confidence to abstain when a label is unreliable?

The primary architectural base is the one-dimensional residual CNN for raw I/Q by T. J. O'Shea, T. Roy and T. C. Clancy (2018). The CCLDNN of Z. He and X. Zeng (2024) is the RadioML 2016.10A benchmark reference.

[Independent simulated validation](../results_paper/validation_v1/REPORT.md) | [Revised IEEE paper](../results_paper/validation_v1/manuscript.pdf) | [Evidence matrix](../results_paper/validation_v1/claim_to_evidence_matrix.md)

Run from the project root after installing `requirements.txt`. Both archives must be in `DATA_DIR` for the full suite. Use the original standard-CFO `signal_dataset.npz` and the converted `radioml_2016a.npz`. The converter uses the simulator's class IDs, regardless of the key order in the source pickle.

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

Times are per request for 1 or 100 frames with 20 dropout draws over ten calls, excluding startup, parsing and HTTP. See the [benchmark](../results_paper/phase2/cpu_benchmark.json) and [eight demo responses](../results_paper/phase3/service.json).

- [IEEE manuscript](../paper/manuscript.pdf) · [Markdown](../paper/manuscript.md) · [Defense guide](../paper/VIVA_QA.md)
- [Full precision by seed](../results_paper/phase3/publication_metrics.csv) · [E1–E6 summary](../results_paper/phase2/summary.csv) · [Paired ablations](../results_paper/phase2/E5_ablation.csv) · [Channel and CFO figure](../results_paper/phase2/figures/E6_sensitivity.png)
- [Calibration](../results_paper/phase3/metrics.csv) · [Routing](../results_paper/phase3/routing.csv) · [Windows](../results_paper/phase3/windows.csv) · [Seed 2026 reliability](../results_paper/phase3/s2026/reliability.png) · [Signal examples](../plots/02_modulation_gallery.png)

## Entry points

```bash
# Local CPU verification. The validation and test splits retain their full sizes.
bash reproduce.sh smoke --seeds 2026 2027 2028 --epochs 2

# Kaggle T4 or P100. Run inside a writable working copy.
DATA_DIR=/kaggle/input/my-datasets bash reproduce.sh kaggle --seeds 2026 2027 2028 --epochs 60

# Only simulated experiments, with a fresh output directory.
python -m paper.suite --experiments E1 E5 E6 --epochs 2 --smoke --seeds 2026 --out-dir results_paper/_smoke/sim_check

# End after validation, with no test inference.
python -m paper.suite --experiments E1 --validation-only --seeds 2026 2027 2028 --epochs 60 --out-dir results_paper/selection_only
```

The smoke and Kaggle defaults write to `results_paper/_smoke/phase2` and `/kaggle/working/results_paper/phase2` respectively. Use `PYTHON_BIN` to select the interpreter. The runner refuses to overwrite an existing output root. Use a fresh `OUT_DIR` for a distinct planned study. Do not rerun a frozen checkpoint to recreate figures.

The smoke training sample is a fixed seed-2026 random sample of 512 training rows per source before eligibility filtering. Normal-only models exclude simulated anomalies. Full runs use all eligible training rows. Every run uses Adam, batch size 256, learning rate 0.001, weight decay 0.0001, random phase augmentation and the specified epoch count. The full default study fits 60 models and evaluates 27 selected models across three seeds. Budget GPU time accordingly. A two-epoch smoke run validates the pipeline only.

## Experimental design

| ID | Training and evaluation | Reused outputs |
|---|---|---|
| E1 | All heads, simulated | Per-SNR modulation accuracy, 11-class confusion, MAE by tier, anomaly ROC-AUC and F1, per-type detection and 5-class confusion |
| E2 | Modulation and SNR on RadioML | Within-source reference |
| E3 | Simulated to RadioML and RadioML to simulated | Each model uses only its source for training and validation |
| E4 | Both training sets concatenated after normal-frame filtering | Evaluate on each target and compare with the corresponding single-source runs |
| E5 | Modulation only, modulation + SNR, all tasks, plain CNN, I/Q with isolated auxiliary gradients, FFT toggle and CFO toggle | Seed-paired changes in percentage points |
| E6 | Raw and compensated all-task pipelines | AWGN versus three-tap Rayleigh and five bins of true absolute CFO on the same standard simulated rows |

E3 and E4 reuse the same single-source checkpoints. E4 uses the union of both validation splits and the natural source frequencies. No RadioML fault labels are inferred. The plain model removes residual additions with depth and widths fixed. Default E5 and E6 contrasts share the all-task reference, loss weights and split. Each CFO condition trains and evaluates with its own preprocessing, so the comparison measures the complete pipeline change.

## Validation and frozen evaluation

1. The runner checks split sizes and records archive SHA-256 values. The fitting function receives training and validation arrays only. NPZ decompression can read an entire array internally. Only rows selected by the stored training and validation IDs enter development. Simulated validation has 7,741 rows and RadioML validation has 33,000.
2. Validation chooses the binary threshold maximizing F1 at each epoch. Ties favor the highest threshold. The epoch score is `modulation_accuracy - 0.025 * snr_mae_db + anomaly_f1`, omitting absent terms. The earliest maximum wins. Regression and modulation losses and metrics use normal frames. Binary detection uses all simulated frames. Type classification uses true anomalies, including missed detections.
3. E1, E5 and E6 share the all-task sweep. Cross the SNR weights 0.1, 0.25, 0.5, 1.0 with binary anomaly weights 0.25, 0.5, 1.0. Type weight and SmoothL1 beta are 1. Average the best validation scores across paired seeds. Ties favor grid order. Use the chosen pair for all all-task ablations. The two-head reference uses fixed SNR weight 1. Use `--no-sweep` for a prespecified all-task pair of 1 and 0.5.
4. All selected checkpoints are frozen before any test split is requested. The evaluator checks the digest, epoch and threshold and exclusively creates `test_started.json` before prediction. Each checkpoint processes each declared target once in batches. All metrics reuse those predictions. A repeated or interrupted pass is blocked in that run directory. Cross-source models have one pass per distinct target.
5. The simulated test set includes 7,659 rows, of which 6,600 are normal and 1,059 anomalous. RadioML has 33,000 test rows. No test score ranks models, adjusts thresholds or selects weights. Historical test exposure documented in the [Phase 1 audit](AUDIT.md) still limits independence. Report it when publishing and keep smoke results separate.

## Signal processing

`--cfo-compensate` enables a fourth-power FFT with 1,024 bins, quadratic interpolation and frequency de-rotation. The initial carrier phase remains unknown. The estimator assumes a fourth-power spectral line. Aliasing starts at ±0.125 cycles per sample and noise or unsupported modulations can yield a spurious peak. Accuracy gains are an empirical question.

New simulator archives store a signed `cfo` vector. For older archives, E6 replays the seed-2026 generator in memory and checks I/Q and label alignment on the test rows before grouping results. A mismatch aborts E6. Offsets never enter the model. The upper endpoint belongs to the last bin. The lower-CFO archive is a separate benchmark.

`--use-fft` concatenates a learned projection of per-frame normalized, shifted 128-bin log magnitude with detached time features for the auxiliary heads. Modulation logits use the time branch alone. E5 includes a seventh arm, `grad_only`, with detached time features and no FFT. Contrast it against raw I/Q to measure gradient isolation. Compare the FFT arm against `grad_only` to measure adding the spectrum while gradients remain isolated. Both use the same validation-selected auxiliary weights. Historical six-arm reports remain readable. The flags set the all-heads reference. E5 flips each flag independently, and E6 compares both CFO conditions. The default reference has both off.

## Outputs and verification

Each candidate saves `config.yaml` (JSON syntax, valid YAML 1.2), `history.csv`, `val_metrics.json` and `best_model.pt`. Selected folders also contain `frozen.json`, `test_started.json` and `test_metrics.json`, keyed by target. The root contains the experiment plan, `selection.json` for the grid, `selected.json`, `summary.json`, `summary.csv`, `tables.csv`, E5 paired contrasts and 300-DPI PNG figures. Means use equal seed weights. Standard deviations use the sample denominator n−1 and are empty for a single seed. Matrix rows represent true classes. Type order is tone, clipping, impulsive noise, OFDM, chirp. The ROC grid contains 201 uniformly spaced FPR values. AUC uses the original score ranking.

```bash
python -m paper.report results_paper/_smoke/phase2
python -m paper.verify results_paper/_smoke/phase2
```

The report command reads only stored metrics. Verification also checks checkpoint hashes and consistency between saved artifacts. The verifier cannot establish the history of an external dataset or prevent someone from deliberately copying weights to a new directory.

The older `paper/run_experiment.py` and `paper/run_all.sh` presets now produce validation-only records. Their historical task names and legacy completion checks remain for compatibility. Use `python -m paper.suite` for E1–E6. The standalone `train.py` Stage A path keeps its original post-training test evaluation for existing callers. The paper runner never invokes that path.

## Phase 3 calibration

```bash
# Select the Phase 2 all-heads winners for all three seeds.
bash reproduce.sh calibrate --seeds 2026 2027 2028

# After full training, point to the matching archive and study.
DATA_DIR=/kaggle/input/my-datasets bash reproduce.sh calibrate --device cuda \
  --phase2-dir /kaggle/working/results_paper/phase2 \
  --out-dir /kaggle/working/results_paper/phase3

# Recreate tables and plots from saved records without model inference.
python calibration.py --report-only --out-dir results_paper/_smoke/phase3
```

The runner checks the original archive and selected checkpoint hashes. It freezes every seed's calibration before loading the test split. This is a new uncertainty evaluation of previously scored models on an already exposed benchmark. It cannot establish independence from historical test results. Each Phase 3 output root is exclusive. A started test pass cannot be repeated there.

* Temperature minimizes mean NLL over deterministic validation modulation logits. The search bounds are 0.01 to 100 and include T=1. All 7,741 validation rows receive inference. Modulation metrics and tuning use 6,600 eligible normals. Anomalies have no reliable 11-class target. The test split likewise contains 6,600 normals and 1,059 anomalies.
* Deterministic and MC metrics are reported separately. ECE uses 15 equal-width top-confidence bins. Brier is the mean sum of squared class errors. NLL is in nats. Reliability plots show occupied deterministic bins only. A model close to uniform guessing can have low ECE.
* BatchNorm remains frozen. The deterministic trunk runs once per batch. All heads use 20 shared dropout draws with p=0.3. Average the temperature-scaled softmax probabilities, then take the largest class probability. Multiply SNR predictions by 20 to obtain dB. The SNR confidence is 1/(1 + population standard deviation in dB / 5 dB). The fixed scale gives confidence 0.5 at 5 dB of spread. It is a heuristic and is configurable with `--alpha-s`.
* Joint confidence multiplies modulation and SNR confidence. The validation grid spans 0.10 through 0.95 in steps of 0.01. Maximize normal coverage subject to at least 90% empirical accuracy among accepted normals. Ties favor the lowest threshold. If no point qualifies, record `validation_target_met=false` and use 0.95 as a fallback. Empty accepted sets have undefined accuracy. The descriptive confidence-ranking plot includes scores outside the tuning grid. Test rankings never select the threshold.
* `routing.csv` counts confidence-only review decisions. Low-SNR and anomaly rows overlap. The saved Phase 2 binary threshold is a separate signal, so confidence rejection is not an anomaly detection statistic.
* The archive has no continuous recordings. The window plot uses independent normal frames grouped by exact class and SNR in stored order. Within each cell use complete 16-frame blocks for every W, discarding incomplete tails. This leaves 3,520 matched test frames. Report non-overlapping groups of 1, 4, 8 and 16 windows. The proxy cannot establish temporal performance.

### Python inference

```python
import json
from pathlib import Path
from calibration import predict_frames, aggregate_windows
from model import load_model_checkpoint
from paper.protocol import digest

root = Path("results_paper")
config = json.loads((root / "phase3/s2026/calibration_config.json").read_text())
path = root / "phase2" / config["source"] / "best_model.pt"
if digest(path) != config["checkpoint_sha256"]:
    raise ValueError("Wrong checkpoint for calibration")
model, _ = load_model_checkpoint(path)
model.eval().requires_grad_(False)
# frames contains 16 consecutive unit-power I/Q frames shaped (16, 2, 128).
prediction = predict_frames(model, frames, config)
p, snr_db = aggregate_windows(prediction["probabilities"], prediction["snr_mean_db"], 16)
```

Use the same model, seed, batch layout and runtime for exact replay. The API returns separate confidence flags, binary anomaly probabilities and five conditional type probabilities. Window aggregation takes complete consecutive groups from one recording. The single-frame threshold has not been calibrated for aggregated windows.


## Audit the imported study

Use the original Version 4 simulated archive in data and the exported weights at their recorded paths. The thresholds were fitted locally after the Kaggle export. These commands verify hashes and recompute summaries without scoring test frames again.

~~~bash
python checks.py --calibration-dir results_paper/phase3
python -m paper.audit
cd paper
tectonic manuscript.tex
~~~

The [verification record](../results_paper/phase3/verification.json) covers 60 fits, 27 frozen models, 36 model-target pairs and 18 study figures. The [selected paths](../results_paper/phase2/selected.json) identify each run. Derived accuracy, review, coverage and recall values use percent, paired differences use percentage points and SNR error uses dB. ROC-AUC, F1 and calibration scores retain native units. Normal SNR bins have equal counts. Type accuracy divides the confusion trace by all true anomalies. No residual second moments were saved, so RMSE is unavailable.

Inspect the [E1 modulation matrix](../results_paper/phase2/figures/E1_modulation_confusion.png), [type matrix](../results_paper/phase2/figures/E1_type_confusion.png), [E5 comparison](../results_paper/phase2/figures/E5_comparison.png), [coverage](../results_paper/phase3/s2026/coverage.png) and [window curves](../results_paper/phase3/s2026/windows.png). The last two plots show seed 2026.
