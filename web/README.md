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

## Captures and plots

Select one of eight synthetic examples, or upload one recording. Click Analyze after changing the signal or correction switch. The initial example uses QPSK at +18 dB. A demo name describes the generator. Predictions and fault flags come from the same analysis as file uploads.

Use real numeric I and Q in (2,N), (N,2) or (W,2,128) order. NPY files hold one array. NPZ keys are X, iq or arr_0. CSV supports an optional I,Q header. Maximum size is 8 MiB including uncompressed NPZ contents, with at most 1,024 complete windows. Incomplete tails are counted and discarded. Non-finite recordings or windows with average power at or below 1e-6 are rejected. Object arrays and pickle loading are disabled.

Waveform and constellation show up to 2,048 normalized input samples before optional CFO correction. Hovering a sample links both views. The spectrum averages all 128-bin linear power spectra before converting to dB relative to unit power. Its cursor uses cycles per sample because frequency bins have no one-to-one correspondence with time samples. Expand any plot with its corner button. Use Escape to close.

## Model and threshold setup

The API searches results_paper for frozen all-heads models, preferring full training, matching Phase 3 calibration, the all-task reference and then the highest validation score, in that order. Keep the weights, frozen.json, config.yaml and matching Phase 3 directory when transferring a study. Set SIGNAL_CHECKPOINT to override the checkpoint path and SIGNAL_DEVICE to cpu or cuda to override the device. Calibration is matched by SHA-256. Restart the API after mounting new artifacts.

Without weights the API enters initialized preview mode. Without calibration it sets a review threshold of 1.0. Without diagnostic references, numerical diagnostics still appear but cannot independently trigger rules. Smoke predictions have very low confidence and are unsuitable for deployment. The API reports these states at /health and /info.

From the project root, create the checks file beside each matching calibration_config.json.

```bash
bash reproduce.sh checks
# For a full study, use its original archive and calibration directory.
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
