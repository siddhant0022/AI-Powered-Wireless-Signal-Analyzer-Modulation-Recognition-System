# Publication study v1 · development evidence

Read the [baseline audit, compute assumptions and staged plan](AUDIT.md) first. All new estimates here use historical **validation** data, including threshold fitting and scoring. They are optimistic descriptive results. No additional test inference, training, production policy change or fresh final sampling is part of this increment.

## Run from the repository root

Use the environment in requirements.txt with NumPy 2.x for the project's trapezoidal PR integration. Mount the original simulated and converted RadioML NPZ files in data and the full Phase 2 checkpoints at their recorded locations. Use CPU by default. Set --device cuda for the confidence comparison on Kaggle.

~~~bash
python -m research.integrity
python -m research.selective --seeds 2026 2027 2028 --targets .85 .90 .95
# Supply the new validation directory printed by the previous command.
python -m research.summary "$VALIDATION_RUN"
python -m research.diagnosis "$VALIDATION_RUN"
python -m pytest -q -p no:cacheprovider
~~~

Each command creates a distinct results_publication/v1 directory. Keep the validation NPZ files with the run for offline replay. They are local Git-ignored caches. The manifest records code hashes in addition to the base commit because the research work is uncommitted. Reusing the seed alone cannot reproduce identical CPU and GPU dropout masks. Hashes in complete.json refer to local file bytes before any newline conversion. The integrity manifest records split-index digests and per-array hashes. Its duplicate screen detects identical full-frame bytes only. The screen cannot certify independence under cropping, gain, rotation or re-encoding.

## First comparison

[Validation manifest](../results_publication/v1/validation-20261229T063350Z-2a7b4ec6/manifest.json) · [Cutoffs](../results_publication/v1/validation-20261229T063350Z-2a7b4ec6/validation_fit.json) · [Seed and tier counts](../results_publication/v1/validation-20261229T063350Z-2a7b4ec6/policies.csv) · [Paired contrasts](../results_publication/v1/summary-20261229T063633Z-6fe46e5c/policies.csv)

The three frozen all-heads models each process 7,741 simulated validation frames in original order. All nine policies share the 6,600 eligible normal rows. Deterministic methods use deterministic labels. Entropy uses the unscaled MC mixture and energy uses deterministic logits at unit temperature. Negative energy is log-sum-exp. Both scores are oriented so larger means more confident. MC variants use the maximum probability after averaging 20 temperature-scaled draws. Joint variants multiply by the original SNR factor. The existing joint method was re-fitted with the common search rather than its historical 0.01 grid.

| Confidence | Coverage at 85% | At 90% | At 95% | AURC |
|---|---:|---:|---:|---:|
| Deterministic maximum | 52.35% | 45.60% | 39.80% | 0.16475 |
| Deterministic scaled | 52.40% | 45.49% | 39.75% | 0.16474 |
| MC maximum | 52.17% | 45.26% | 39.63% | 0.16486 |
| MC with deterministic T | 52.11% | 45.19% | 39.60% | 0.16478 |
| MC with mixture T | 52.09% | 45.15% | 39.62% | 0.16490 |
| Negative entropy | 51.34% | 43.95% | 38.01% | 0.16714 |
| Negative energy | 49.18% | 40.40% | 33.28% | 0.17708 |
| Joint with deterministic T | 51.68% | 44.87% | 39.37% | 0.16755 |
| Joint with mixture T | 51.59% | 44.75% | 39.28% | 0.16868 |

Each target uses maximum coverage among feasible distinct score boundaries. Ties stay together. Infeasible policies have null thresholds and metrics. Zero accepted rows under a valid threshold have zero coverage and undefined accuracy. Tiers reuse the global threshold. Coverage divides accepted count by eligible normals. Risk divides wrong accepts by accepted count. The count of rejected errors is relative to all model errors, while rejected correct predictions are lost opportunities. AURC integrates risk using the right endpoint of each coverage increment. Smaller is better. Fixed-split sample SD describes training variation. No sampling confidence interval is warranted for the fitted policy on these same rows.

The deterministic maximum gained 0.73 ± 0.51 percentage points of coverage over the joint deterministic-temperature score at the 90% target. This paired development contrast motivates a prospective comparison. It does not validate a replacement decision rule.

## Calibration

[Seed-level scores](../results_publication/v1/validation-20261229T063350Z-2a7b4ec6/calibration.csv) · [Summary](../results_publication/v1/summary-20261229T063633Z-6fe46e5c/calibration.csv) · [Risk, reliability and histograms](../results_publication/v1/validation-20261229T063350Z-2a7b4ec6/validation_2026.pdf)

The mixture objective is the mean negative log of the average true-class probability. Use log-softmax and log-sum-exp on the same cached draws for every temperature. Compare bounded log-temperature optimization against unit temperature, deterministic temperature and endpoints. The fitted temperatures in seed order were 1.01035, 0.91842 and 0.99280. Scoring uses the deployment probability average. ECE uses the original 15 bins.

| MC scaling | ECE | NLL | Brier |
|---|---:|---:|---:|
| None | 0.01905 | 1.18897 | 0.50483 |
| Deterministic T | 0.02531 | 1.19137 | 0.50527 |
| Direct mixture T | 0.01908 | 1.18868 | 0.50477 |

The direct fit improves NLL in sample by construction. Relative to no scaling the gain is small, ECE is slightly worse and the joint score does not gain coverage. A regression test found that exponentiating the log-temperature lower bound can return 0.009999999999999995. The input check now uses the same exponentiated endpoints. None of the fitted reference temperatures were near the boundaries.

## Operational decision replay

[Counts and rules](../results_publication/v1/diagnosis-20261229T063846Z-a659a499/decision_counts.csv) · [Family breakdown](../results_publication/v1/diagnosis-20261229T063846Z-a659a499/families.csv) · [Binary scores](../results_publication/v1/diagnosis-20261229T063846Z-a659a499/binary.csv)

This comparison reuses the original per-seed temperatures, binary and review thresholds with cached batched CPU draws. The model arm suppresses binary alarms. The gated arm adds the confidence cutoff. The rules arm also applies the validation DSP thresholds and calls the production decision engine in priority order. All 7,741 rows are valid. This replay excludes upload handling, malformed data and per-request RNG resets.

| Mean over seeds | Model | Gated | Rules |
|---|---:|---:|---:|
| Accuracy among accepted normals | 55.33% | 90.28% | 90.02% |
| Normal coverage | 98.79% | 44.53% | 42.37% |
| Healthy false-alarm rate | 1.21% | 1.21% | 4.08% |
| Faults accepted out of 1,141 | 394.00 | 44.33 | 18.00 |
| Correct fault labels out of 1,141 | 727.00 | 727.00 | 764.00 |
| Wrong fault labels out of 1,141 | 20.00 | 20.00 | 35.67 |

A missed alarm can still be deferred. Correct identification requires a positive decision and the correct type. The rule system trades fewer accepted faults for more healthy alarms and incorrect type assignments. Two seeds fell below 90% accepted accuracy after applying rules. Costs and confidence intervals should be specified before independent confirmation.
