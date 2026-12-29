# Physical-Layer Wireless Signal Diagnosis & Uncertainty-Aware Automatic Modulation Classification

## Decision

The evidence supports a conference paper on selective recognition and fault-handling trade-offs in independent simulated evaluation data. Deterministic confidence was competitive at a common observation budget. The results do not warrant a production change. No GPU training, weight update, online upload or commit was performed.

[IEEE paper](manuscript.pdf) · [Claim matrix](claim_to_evidence_matrix.md) · [Complete results](master_results_table.csv) · [All paired contrasts](paired.csv) · [Study design](protocol_manifest.json) · [Bibliography](literature_manifest.json) · [File inventory](inventory.csv)

## Study boundary and integrity

Development comprised the historical runs and previous pilot analyses. The [frozen protocol](../../paper/validation/PROTOCOL.md) locks the generation, inclusion and scoring rules. The local SHA-256 record is 8a1e8d1304a670afc6d3a84dfc40ef6eacf7f0be2245d53e99e089998eb09084. The manifest records 10:50:49 UTC and the [exclusive confirmation claim](confirmation_4026/claim.json) 10:51:13 UTC on 29 December 2026. This is local evidence of order without independent timestamp attestation.

| Partition | Recordings | Normal | Trained challenges | Unfamiliar | Windows |
|---|---:|---:|---:|---:|---:|
| 3026 calibration only | 1,720 | 1,320 | 400 | 0 | 27,520 |
| 4026 confirmation | 3,280 | 2,200 | 600 | 480 | 52,480 |

One independent RNG child generated each 2,048-sample signal before windowing. Each modulation, SNR and channel cell has five normal confirmation recordings. Each challenge has three per SNR and channel. The design spans −20 to +18 dB in 2 dB steps, AWGN and three-tap fading with noise and a common frequency offset within ±0.01 per recording. Each accepted window is finite, above the power floor and normalized. [Group keys](confirmation_4026/groups.csv) join recording IDs to the generator index, class, family, SNR, channel and offset. Family codes follow the [partition design](confirmation_4026/partition.json). No frame or recording overlap was found. Independence refers to random draws within related simulated environments. There are no new receiver captures.

After calibration the three frozen checkpoints each traversed 4026 once. One common encoding produced a deterministic output and 20 dropout-head draws per window. Batches preserved the MC evaluation convention, with a dedicated RNG stream per model. First-window tasks have one independent observation per recording. The paired bootstrap uses all three fixed models on identical resampled recording IDs in each class × channel × SNR stratum. The [95% percentile intervals](confirmation_4026/intervals.csv) use 1,000 draws. [Paired differences](paired.csv) also show per-seed contrasts and descriptive Student intervals over three training seeds, with two degrees of freedom. These address different uncertainties. Secondary endpoints have no multiplicity correction. All versions of the method were fixed before confirmation. Future changes require exploratory_post_confirmation/ and a new independent root.

## Historical comparisons and research readiness

| Quantity | Earlier evidence | Independent confirmation |
|---|---|---|
| Full model, normal modulation | 54.83 ± 0.53% deterministic test | 54.42 ± 1.76% deterministic, 54.38 ± 1.38% MC at deterministic T |
| Binary anomaly ROC-AUC | 0.940 ± 0.002 on five trained categories | MC 0.927 on trained categories, 0.844 on four unfamiliar families |
| Joint confidence, coverage / accepted accuracy | Phase 3 test 44.28 / 91.06% | 44.70 / 91.01% after common 3026 cutoff search |
| Deterministic ECE before / after | 0.015 / 0.015 rounded | 0.030 / 0.028 |
| MC ECE unscaled / deterministic T | 0.020 / 0.026 | 0.033 / 0.033 |
| Negative-SNR W1 to W16 | 29.20 to 44.24% on independent-frame proxy | 27.33 to 43.67% on continuous prefixes |
| MC gate to rules, healthy alarms | 1.21 to 4.08% on development | 1.09 to 4.03% |
| MC gate to rules, accepted faults | 44.33 to 18.00 of 1,141, −59.40% | 118.33 to 99.67 of 1,080, −15.77% |

The last comparison changes prevalence and challenge composition. The historical magnitude does not transfer. The original calibration cutoff is retained in operational diagnostics, distinct from the common target search. E1 SNR MAE remains a historical 3.15 ± 0.27 dB. This study did not independently confirm an SNR MAE claim.

**Baseline check.** Six frozen E5/E2 models produced finite 11-class logits on validation inputs. [Baseline parity](baseline_parity.csv) recomputes equal-bin band averages from frozen test reports. E5 simulated modulation-only reached 58.70 ± 0.22% overall, 85.84 ± 0.07% at 0–18 dB and 87.85 ± 0.25% at 8–12 dB. E2 RadioML reached 62.68 ± 0.20%, 93.01 ± 0.11% and 94.01 ± 0.19%. The published [CCLDNN benchmark](https://www.mdpi.com/2079-9292/13/9/1604) reports strong positive-SNR performance, with 79.27%, 82.14% and 84.09% at 8, 10 and 12 dB. The 754,459-parameter reference and our 228,748-parameter E2 and 220,427-parameter E5 models differ in training budgets, tasks or data. Agreement in trend does not verify replication.

**Research gap and outline.** [O’Shea, Roy and Clancy](https://doi.org/10.1109/JSTSP.2018.2797022) anchor the residual raw-I/Q architecture. The 17-entry register includes reviews of deep AMC, traditional-to-learned methods and transfer, plus a separate [comparative AWGN SNR benchmark](https://doi.org/10.1109/26.871393). The latter is a comparative study. Proceedings links identify editions without verified DOIs. The cited preprints are marked. The research question connects confidence cost, safety, unfamiliar waveforms and observation length under one frozen evaluation. Sections I–II establish this gap, III–IV define simulation and decisions, V separates fitting and testing, VI compares historical, independent and exploratory results, and VII–VIII bound the claims. No priority or first-ever claim is needed.

## Confidence and calibration

All percentages below use first windows of normal recordings. Wrong means incorrect accepts divided by all normals. The original validation column is development coverage. The other columns use frozen 3026 cutoffs targeting 90%. Equal-rank accuracy uses 990 accepted cases per checkpoint. [All 85/90/95 target results](confidence.md) · [Per-seed and SNR results](confirmation_4026/selective.csv) · [Equal coverage](confirmation_4026/fixed_rank.csv)

| Score | Development coverage | Coverage | Accepted accuracy | Wrong | AURC | Accuracy at 45% |
|---|---:|---:|---:|---:|---:|---:|
| Maximum softmax | 45.60 | 46.08 | 90.07 | 4.58 | 0.16455 | 90.84 |
| Scaled maximum | 45.49 | 45.88 | 90.15 | 4.52 | 0.16453 | 90.74 |
| MC maximum | 45.26 | 45.53 | 90.55 | 4.30 | 0.16500 | 90.74 |
| MC with deterministic T | 45.19 | 45.92 | 90.16 | 4.52 | 0.16514 | 90.81 |
| MC with mixture T | 45.15 | 45.42 | 90.76 | 4.20 | 0.16506 | 90.81 |
| Joint | 44.87 | 44.70 | 91.01 | 4.03 | 0.16612 | 90.61 |
| Joint with mixture T | 44.75 | 45.35 | 90.62 | 4.27 | 0.16684 | 90.88 |
| Negative entropy | 43.95 | 43.98 | 91.01 | 3.95 | 0.16695 | 90.00 |
| Negative energy | 40.40 | 39.62 | 91.04 | 3.52 | 0.17782 | 88.32 |

At 85/90/95% targets, deterministic coverage was 51.71/46.08/40.03% and realized accuracy 86.03/90.07/94.44%. The 95% target failed on average. Deterministic minus joint coverage was +0.18, +2.05 and +1.91 percentage points for seeds 2026–28. Mean +1.38 pp had a recording interval of +0.88 to +1.86 pp and a seed interval of −1.20 to +3.96 pp. Conditional accuracy differences were −0.54, −1.33 and −0.95 pp, mean −0.94 pp with recording interval −1.56 to −0.32 and seed interval −1.91 to +0.04. Seed 2026 achieved 88.73% and 89.27% respectively. Mean AURC difference −0.00156 had seed interval −0.00415 to +0.00103. The evidence supports competitiveness, without establishing equivalence or general superiority.

| Predictor | ECE, 15 bins | NLL | Brier |
|---|---:|---:|---:|
| Deterministic | 0.03047 | 1.20699 | 0.51007 |
| Deterministic with original T | 0.02789 | 1.20275 | 0.50968 |
| MC | 0.03298 | 1.20891 | 0.51006 |
| MC with original T | 0.03313 | 1.21081 | 0.51060 |
| MC with mixture T | 0.02880 | 1.20867 | 0.50985 |

Deterministic T values were 1.17294, 1.05718 and 1.16482. Fixed-draw mixture fits gave 1.00595, 0.90584 and 0.94535. The mixture improved mean ECE descriptively but its NLL difference from raw MC was −0.00024 [−0.00100, +0.00052]. The interval against MC with deterministic T also crossed zero. [Calibration by SNR](confirmation_4026/calibration.csv) and [bin data](confirmation_4026/bins.csv) preserve all cases. Plots pool bin counts for visualization and average risk over seeds on a common coverage grid. Reported ECE averages seed metrics.

![Risk and calibration](figures/risk_reliability.png)

## Optimization and domain probes

Training-only analysis used RNG 78514. After the matched feature draws, six batches of 96 were drawn without replacement within each of the natural, low, medium and high pools. The natural and tier panels may overlap. Identical indices were used for each model and seed, with evaluation-mode normalization and dropout, no updates. The five groups are the stem, residual stage 1, convolution plus stage 2, convolution plus stage 3, and shared.0. The [raw gradient table](probes/gradients.csv) separates individual weighted losses from pairwise cosines. Blank cosine indicates an inactive path.

| All heads, natural batches | Modulation | Weighted SNR | Binary | Type |
|---|---:|---:|---:|---:|
| Loss share (%) | 71.21 | 0.77 | 20.79 | 7.23 |
| Stem norm | 0.663 | 0.025 | 0.983 | 0.740 |
| Bottleneck norm | 0.823 | 0.060 | 0.865 | 0.863 |
| Bottleneck conflict with modulation (%) | — | 27.78 | 50.00 | 33.33 |

Binary conflict was 38.89% in each separately drawn tier and 50.00% in the natural panel. There is little basis for a tier-specific remedy. Two-task modulation/SNR conflict was 33.33% in natural bottleneck probes. Detached auxiliary gradients were zero. In training there were 2,800 examples per normal class, 30,800 normal labels for modulation and SNR, 36,100 binary labels, and 5,300 fault-only type labels (1,049–1,067 per type). Positive weighting of 5.81 and sparse type supervision can give large gradients even when aggregate losses look small.

Historical two-task accuracy fell just 0.31 pp from modulation-only versus 3.87 pp for all heads. Detachment recovered 3.29 pp and FFT added 0.63 pp. Binary F1 dropped from 0.736 to 0.366 on detachment and reached only 0.369 with FFT. Strong shared fault gradients are a plausible mechanism. Removing them limits the encoder’s ability to learn fault-specific cues. Endpoint gradients cannot identify the causal training path.

**Domain comparison.** Eight training normals per class and exact SNR per source gave 1,760 each. [Signal statistics](probes/signal.csv) report empirical W1 / KS / JS bits using 48 common histogram bins for scalar features. Envelope distances were 0.0342 / 0.0591 / 0.0061, phase resultant 0.0948 / 0.1517 / 0.0539, instantaneous-frequency SD 0.0299 / 0.2347 / 0.1113 and absolute frequency weighted by normalized spectral power 0.0236 / 0.2574 / 0.1241. The last KS was 0.168, 0.716 and 0.468 by ascending tier. It reached 1.0 on high-SNR GFSK, CPFSK, WBFM, AM-DSB and AM-SSB, each with just 40 frames per domain. Wrapped angle distances depend on the phase cut. PSD distances use the 128 frequency bins directly.

The [embedding comparisons](probes/embedding.csv) use 128-D pre-dropout representations. Divide centroid distance by pooled within-source RMS spread. Biased Gaussian-kernel MMD² uses the median pairwise distance of every seventh pooled feature as bandwidth per model. Standardized centroid / MMD² were 0.222 / 0.0160 for simulated, 0.328 / 0.0455 for RadioML and 0.228 / 0.0179 for mixed. PCA centers the entire balanced pooled sample separately per model and projects onto its first two covariance eigenvectors. The figure uses seed 2026, with all other coordinates saved. Axes across panels are unrelated.

![Matched source projections](figures/domain.png)

The simulator specifies channel, offset and impairment labels. The converted archive documents 220 class/SNR keys, normalization and splits. [GNU Radio provenance](https://pubs.gnuradio.org/index.php/grcon/article/view/11) does not supply per-frame tap or oscillator labels here. The local RadioML SHA starts a67e9b46 versus cf1d0fee in the Kaggle configuration. Prior validation replay matched all three confusion matrices. File equivalence remains unproven. Source size is 154,000 / 36,100 = 4.27, rising to 5.00 for the 184,800 eligible mixed normals. Historical transfer reached 40.53% simulated to RadioML and 25.85% in reverse. Mixed training trailed in-domain specialists by 1.70 and 0.68 pp respectively. Source balancing is the simplest controlled test before assuming a physical augmentation model or introducing a domain objective.

## Unfamiliar waveforms and continuous recordings

Each row contains 120 independent challenge recordings. Percentages are mean first-window decisions of the full pipeline. Alarm suppresses the modulation label. Review defers without a positive fault declaration. Accepted is the false acceptance rate. ROC and trapezoidal PR areas use the continuous MC binary score against 2,200 normals, before DSP overrides.

| Family | Exposure | Alarm % | Review % | Accepted % | ROC | PR |
|---|---|---:|---:|---:|---:|---:|
| Tone jammer | impairment | 64.72 | 27.78 | 7.50 | 0.922 | 0.728 |
| Clipping | impairment | 98.33 | 0.83 | 0.83 | 0.891 | 0.687 |
| Impulses | impairment | 80.83 | 19.17 | 0.00 | 0.962 | 0.842 |
| OFDM | supervised | 23.89 | 76.11 | 0.00 | 0.910 | 0.388 |
| Chirp | supervised | 62.22 | 34.17 | 3.61 | 0.947 | 0.740 |
| PPM4 | unfamiliar | 49.17 | 43.61 | 7.22 | 0.923 | 0.614 |
| DCSK | unfamiliar | 35.56 | 62.78 | 1.67 | 0.904 | 0.496 |
| 4FSK | unfamiliar | 3.89 | 38.06 | 58.06 | 0.620 | 0.083 |
| Multitone | unfamiliar | 49.44 | 46.39 | 4.17 | 0.931 | 0.647 |

A new family here means no training generator for that particular waveform. Four-level continuous-phase FSK shares characteristics with supported frequency-shift signals. It remains vulnerable at W16 with 53.89% accepted. The [family table](confirmation_4026/families.csv) includes score and confidence quantiles, label accuracy on normals and SNR cells. [Binary results](confirmation_4026/binary.csv) give ROC / PR of 0.927 / 0.842 on trained challenges and 0.844 / 0.659 on unfamiliar challenges. PR depends on prevalence. Existing outputs cannot name an unfamiliar family. A claim about withholding OFDM or chirp would require training with that family removed from both training and calibration. No such claim is made and no such fits are needed for this challenge.

![First-window false acceptance](figures/unfamiliar.png)

The W-specific 3026 gates below compare joint probabilities at the 90% calibration target. Observing more samples is the intervention. Logit and probability methods use deterministic temperature scaling. All aggregators share the same anomaly score as a control. Times are production analysis wall time per recording.

| W | Samples | Low / mid / high accuracy % | Joint % | Coverage / accepted % | ECE / NLL | Recall % | ms |
|---|---:|---|---:|---|---|---:|---:|
| 1 | 128 | 27.33 / 80.24 / 82.61 | 54.38 | 44.70 / 91.01 | 0.033 / 1.211 | 46.88 | 11.58 |
| 2 | 256 | 30.97 / 81.09 / 83.88 | 56.73 | 47.03 / 91.07 | 0.062 / 1.166 | 42.07 | 15.75 |
| 4 | 512 | 37.39 / 83.64 / 84.42 | 60.71 | 48.26 / 91.89 | 0.109 / 1.138 | 40.28 | 17.65 |
| 8 | 1,024 | 40.24 / 83.64 / 84.24 | 62.09 | 49.52 / 91.13 | 0.127 / 1.127 | 38.70 | 20.61 |
| 16 | 2,048 | 43.67 / 83.94 / 84.55 | 63.95 | 51.47 / 90.34 | 0.149 / 1.124 | 39.20 | 29.56 |

The joint gain was +9.58 pp [8.65, 10.52]. Mean logits reached 63.62% with ECE 0.113 and NLL 1.049, versus mean deterministic probabilities at 63.71%, 0.135 and 1.102. At equal observation length, classifier differences were small. Increased ECE despite falling NLL cautions against reusing a W1 reliability claim. SNR tiers are below 0, 0–9 and at least 10 dB. [All methods and SNRs](confirmation_4026/windows.csv)

![Window count](figures/continuous.png)

## Operational safety

The following W1 decisions use original MC joint thresholds 0.39 / 0.38 / 0.41. Deterministic gating uses 3026 maximum-probability cutoffs 0.556 / 0.522 / 0.576 with the original deterministic binary cutoffs. Refits change only the binary cutoff, maximizing F1 on 3026. Misses include reviews. Wrong type counts every alarm on a novel family because only supervised types are available. Fault counts are means out of 1,080. Accepted-label accuracy uses only accepted normals. The ungated arm always returns a modulation.

| Arm | Healthy alarm % | Missed | Accepted faults | Correct type | Wrong type | Normal coverage % | Accepted accuracy % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Model only | 0.00 | 1,080 | 1,080 | 0 | 0 | 100.00 | 54.42 |
| Deterministic gate | 1.33 | 557 | 121 | 269.33 | 253.67 | 46.03 | 90.06 |
| MC gate | 1.09 | 573.67 | 118.33 | 264.67 | 241.67 | 43.85 | 91.67 |
| Nine rules | 4.03 | 518.33 | 99.67 | 315 | 246.67 | 41.70 | 91.65 |
| MC gate refit | 4.85 | 455.67 | 109 | 302.67 | 321.67 | 43.76 | 91.69 |
| Rules refit | 7.71 | 415 | 92.67 | 341.67 | 323.33 | 41.61 | 91.66 |

Applying stochastic cutoffs 0.671 / 0.719 / 0.591 instead of 0.814 / 0.872 / 0.814 raised MC binary F1 from 0.629 to 0.688 on the complete challenge mix. The cutoff comparison combines probability convention and calibration population changes. The lower cuts also raised healthy alarms and misattribution. At W16 the unmodified rules yielded 1.41% healthy alarms, 77.33 accepted challenges and 33.47% normal coverage at 99.91% accepted accuracy. The high conditional accuracy comes with strong selection.

| Rule removed | Healthy alarm % | Faults accepted | Interpretation relative to intact W1 |
|---|---:|---:|---|
| 2 tone | 2.47 | 174.33 | Largest fault reduction among fault rules, substantial alarm cost |
| 3 clipping | 2.65 | 131.00 | Strong catch and typing gains, alarm cost |
| 4 impulses | 3.70 | 105.33 | Modest acceptance effect, correct typings drop from 315 to 218 |
| 5 supervised unknown | 3.36 | 103.67 | Small acceptance benefit, many cases would be reviewed |
| 6 review | 4.03 | 518.33 | Main protection against acceptance, normal coverage rises to 95.97% without it |

Leave-one-out suppresses the whole condition, including learned and DSP triggers, before fallback. Effects overlap. W1 rules 1–9 fired on average 0, 275.33, 171.33, 119.67, 84, 1,612.67, 166, 408.67 and 442.33 times in 3,280 valid groups. Rule 1 rejected all three invalid HTTP fixtures with status 422. Rules 7–9 describe quality and do not reject labels. [Diagnostic counts](confirmation_4026/diagnosis.csv) · [Per-record decisions](confirmation_4026/decisions.csv) · [Service labels](confirmation_4026/service.csv) · [Parity](confirmation_4026/parity.csv). Cached replay through the production aggregation function had zero rule, anomaly-type or confidence disagreements in 19,680 comparisons. A fresh request can use a different dropout stream.

![Diagnostic trade-off](figures/diagnostic.png)

## CPU benchmark

Production s2026 epoch 58, 229,522 parameters, 946,357 checkpoint bytes. Windows 10, Intel Core i5-6200U at 2.30 GHz, three Torch threads, Python 3.14.8, PyTorch 2.14.1+cpu, NumPy 2.5.4. Fixed synthetic noise, eight warm-ups and 50 timed calls per cell. Rates divide frames by elapsed time, including outliers. Peak working set is cumulative process memory, not per-call allocation. HTTP used serial multipart NPY uploads on a live loopback server with parsing, serialization and response handling.

| Path | W | Median ms | P95 ms | Frames/s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Rule decision | 1 | 0.0062 | 0.0128 | 109,890 | 313.94 |
| Neural deterministic | 1 | 2.02 | 3.13 | 471.88 | 313.94 |
| Neural MC20 | 1 | 6.92 | 8.24 | 146.86 | 314.73 |
| Deterministic maximum | 1 | 2.41 | 3.78 | 377.02 | 314.03 |
| MC joint confidence | 1 | 9.48 | 10.26 | 107.48 | 314.73 |
| Complete analysis | 1 | 11.58 | 12.63 | 88.80 | 314.91 |
| Complete analysis | 16 | 29.56 | 43.29 | 472.79 | 322.43 |
| Complete analysis | 100 | 78.33 | 149.95 | 1,127.96 | 330.27 |
| HTTP | 1 | 29.70 | 72.30 | 24.34 | 337.59 |
| HTTP | 16 | 90.48 | 124.51 | 167.89 | 347.53 |
| HTTP | 100 | 155.15 | 196.74 | 619.22 | 356.82 |

[Primary timings](latency-20261229T105844Z-f26561c5/latency.csv) give a 3.93× median score speed ratio, about 74.55% less time. The MC path includes summary calculations and uses one encoder plus 20 stochastic head draws. This is not a 20-fold encoder speedup. [Interleaved timing control](timing_control/latency.csv) separately measures all nine scores and private copies of the service functions, with deterministic prediction substituted only for timing. The production API requires at least two draws. Median deterministic / MC analysis took 6.31 / 14.99, 20.04 / 31.08 and 130.38 / 169.38 ms at W1/16/100. HTTP took 17.43 / 26.10, 68.23 / 80.96 and 185.01 / 243.14 ms. This second series overlapped other work and had wide tails, including 793 ms P95 at W16 MC HTTP. Avoid pooling series or inferring an SLA.

![Latency](figures/latency.png)

## Verification and limitations

- [Verification record](verification.json) covers 60 historical fits, 27 frozen selections, 36 checkpoint–target evaluations, 4,932 summary rows and three calibration folders. All selected hashes matched the prior audit. The inventory of 138 PT files is a current snapshot. No pre-increment hash was available for every unselected file.
- The archive audit counted 403,000 unique stored frames across four datasets. Both partition stamps and the original configuration hash verified. The earlier 3026 diagnostic rehearsal represented deterministic type labels by one-hot predictions. No cutoff depends on these labels. Final deterministic aggregation used type probabilities.
- The full suite passed twice with 139 tests and two dependency deprecation warnings (Starlette/httpx and W&B codecs.open). A PowerShell wildcard initially selected no tests. Explicit file paths resolved it. The first TeX run lacked a cached math font. A textual table cell resolved it. The final eight-page IEEE PDF has no overfull boxes. The copy in paper/ is byte-identical.
- [Offline export](wandb_offline.json) run yx86ao9s contains 60 trial configs, 3,600 epoch rows, six calibration rows, 8,604 summary rows, 324 confirmation rows, 29 interval rows, 18 baseline rows and six plots. Earlier local offline runs were export checks. No signal archive or weights were uploaded. The [master table](master_results_table.md) includes all historical Phase 2 summary metrics, Phase 3 publication values, development comparisons and current summaries. Phase 3 publication columns retain original units, including percentages. Independent rates are fractions. Empty cells are unavailable values. Seed SD is computed over available values, with counts shown.
- No formal noninferiority margin, field measurements, independent receiver hardware, calibration of long-window probabilities or unseen-family labels. Reused training probes are exploratory. The study cannot show that the same threshold will work under a different source prior or guarantee accepted accuracy. The primary evidence supports a scoped conference evaluation. Broader deployment or robustness claims need additional evidence. Venue page limits and reference formatting need a final venue-specific check.

## Category C decision

No new model is needed for the bounded simulation paper. These are optional extensions, ordered by evidence. Estimates use the earlier planning range of 2,000–10,000 examples/s, 60 epochs and 1.5× overhead on a Kaggle GPU, without measured GPU timings.

1. **Partial auxiliary isolation.** Scale gradients from auxiliary losses into the trunk by 0.25, keeping the heads, weights and schedule fixed. Start with just one 2026 validation fit on 36,100 examples per epoch, 0.09–0.45 GPU hours. Only if the validation trade-off is useful, add two seeds for three fits total, 0.27–1.35 GPU hours. Compare against both existing endpoints. This is desirable for causal work and unnecessary for reporting the measured trade-off.
2. **Source-balanced two-task training.** Hold the 184,800 draws per epoch and optimizer fixed, sample each source with probability 0.5, three fits total, 1.39–6.93 GPU hours. Defer until source provenance and validation endpoints are fixed. Desirable for transfer claims. Even a positive result would not establish receiver performance.

Any new method would use development data and an independent future confirmation set. Seed 4026 is closed.
