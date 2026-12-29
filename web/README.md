# SignalScope

Run the two processes in separate terminals. Use an activated project virtual environment in the repository root for FastAPI.

```bash
python -m pip install -r requirements.txt
uvicorn api.main:app --reload
```

Use Node 22.12 or later for the dashboard.

```bash
cd web
npm install && npm run dev
```

Visit [localhost:5173](http://localhost:5173). Vite forwards /api requests to the local API on port 8000. For a separately hosted UI set VITE_API_URL to the API origin and configure the permitted origin in api/main.py. Run `npm run build` for TypeScript checking and the production bundle. The Vite development proxy is absent from the static build.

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

## Captures and plots

Select one of eight synthetic examples, or upload one recording. Click Analyze after changing the signal or correction switch. The initial example uses QPSK at +18 dB. A demo name describes the generator. Predictions and fault flags come from the same analysis as file uploads.

Use real numeric I and Q in (2,N), (N,2) or (W,2,128) order. NPY files hold one array. NPZ keys are X, iq or arr_0. CSV supports an optional I,Q header. Maximum size is 8 MiB including uncompressed NPZ contents, with at most 1,024 complete windows. Incomplete tails are counted and discarded. Non-finite recordings or windows with average power at or below 1e-6 are rejected. Object arrays and pickle loading are disabled.

Waveform and constellation show up to 2,048 normalized input samples before optional CFO correction. Hovering a sample links both views. The spectrum averages all 128-bin linear power spectra before converting to dB relative to unit power. Its cursor uses cycles per sample because frequency bins have no one-to-one correspondence with time samples. Expand any plot with its corner button. Use Escape to close.

## Model and threshold setup

The API searches results_paper for frozen all-heads models, preferring full training, matching Phase 3 calibration, the all-task reference and then the highest validation score, in that order. Keep the weights, frozen.json, config.yaml and matching Phase 3 directory when transferring a study. Set SIGNAL_CHECKPOINT to override the checkpoint path and SIGNAL_DEVICE to cpu or cuda to override the device. Calibration is matched by SHA-256. Restart the API after mounting new artifacts.

Without weights the API enters initialized preview mode. Without calibration it sets a review threshold of 1.0. Without diagnostic references, numerical diagnostics still appear but cannot independently trigger rules. The trained banner reports epochs and seed. A smoke checkpoint has a separate warning. The API reports these states at /health and /info.

From the project root, create the checks file beside each matching calibration_config.json.

```bash
DATA_DIR=data bash reproduce.sh checks --calibration-dir results_paper/phase3
```

The reference is the 99th percentile per feature over 6,600 normal rows of the 7,741-row simulated validation split. The features are linear FFT peak-to-mean power, excess kurtosis of the envelope (zero sentinel for a constant envelope), and the fraction of sample times where either component reaches 99% of the frame's maximum absolute component. The recording summary uses feature medians. The signed peak bin comes from the mean spectrum. A percentile flag is evidence of a possible fault, not a diagnosis.

## API examples

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/info
curl http://127.0.0.1:8000/demo/jamming_tone
curl -F "file=@capture.npy" "http://127.0.0.1:8000/analyze?cfo_compensate=true&mc_passes=20"
python -m api.benchmark
```

The demo and upload routes accept 2–100 MC passes. Native CFO correction is never applied twice. Modulation probabilities and SNR estimates are averaged across consecutive frames. Reported SNR spread includes both within-frame predictive variance and between-frame variation. The dashboard applies a single-frame confidence threshold to recordings as a heuristic. The calibration_matches field is false for multi-window inference, changed MC settings or extra preprocessing.

The binary score is averaged over windows and compared with the validation threshold. The most probable conditional type supplies the model fault. Rules 2–4 can independently flag diagnostic exceedances in priority order. Rule 5 handles the two modeled unknown types. Faults suppress the effective modulation, preserving model_modulation and the top three candidate scores for inspection. Confidence review precedes the three SNR guidance rules. These five modeled faults do not establish general open-set detection.

The latency benchmark reports warmed CPU analysis over ten calls for one and 100 frames. It includes preprocessing, 20 MC draws, rules and plot array preparation. It excludes startup, upload transfer, parsing and HTTP serialization.


## Production demo check

[Dashboard capture](../results_paper/phase3/dashboard.png) · [Calibration](../results_paper/phase3/s2026/calibration_config.json) · [DSP thresholds](../results_paper/phase3/s2026/check_thresholds.json)

The trained service reports original archive thresholds and a validation target met. The displayed model label remains tentative for review cases. All five fault examples suppress the modulation label.

| Demo | Model label | Displayed label | Status | Rule |
|---|---|---|---|---|
| qpsk_good | QPSK | QPSK | Needs Review | 6 |
| qam16_fair | QAM64 | QAM64 | Needs Review | 6 |
| bpsk_low_snr | AM-DSB | AM-DSB | Needs Review | 6 |
| jamming_tone | BPSK | UNKNOWN | Anomaly | 2 |
| clipping | 8PSK | UNKNOWN | Anomaly | 3 |
| impulsive_noise | AM-DSB | UNKNOWN | Anomaly | 4 |
| unknown_ofdm | WBFM | UNKNOWN | Anomaly | 5 |
| unknown_chirp | WBFM | UNKNOWN | Anomaly | 5 |

### Why the good QPSK demo asks for review

The [recorded production response](../results_paper/phase3/service.json) for `qpsk_good` already averages four 18 dB windows. QPSK wins, but joint confidence is **0.3747998754572804**. This falls below the seed-2026 threshold of **0.39**, so rule 6 returns `Needs Review`. The word "good" describes signal quality. It does not guarantee a confident modulation decision.

A separate high-SNR example crossed the threshold. With the same production model on CPU and 20 dropout draws, 18 dB AWGN 8PSK scored 0.3706185801703734 on the first window and 0.4236106618011786 on the first four together. The latter correctly returned 8PSK with rule 9 and status `OK`. That is the API's high-SNR accepted state. There is no separate `Confident` status.

To reproduce the comparison from the repository root, use the production weights and original configuration.

```python
import numpy as np
from api.main import make_normal_frame, to_iq
from api.inference import Analyzer

runtime = Analyzer(device="cpu")
rng = np.random.default_rng(2032)
frames = np.stack([to_iq(make_normal_frame("8PSK", 18, "awgn", rng)) for _ in range(4)])
for count in (1, 4):
    result = runtime.analyze(frames[:count], mc_passes=20)
    print(count, result["confidence"], result["status"], result["rule"])
```

Agreement can increase the largest averaged class probability. Disagreement or greater SNR spread can reduce confidence. These generated windows illustrate the decision logic. The 90% accuracy target was validated on single normal frames only.
