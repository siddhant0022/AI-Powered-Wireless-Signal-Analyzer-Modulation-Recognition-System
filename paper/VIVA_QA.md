# Viva guide

[Study and equations](manuscript.md) · [Full-precision seed results](../results_paper/phase3/publication_metrics.csv) · [Protocol](README.md)

### Why optimize several tasks?

A classifier always produces a top label. An operator also needs an SNR estimate and evidence of faults. The shared model gave 3.14733 ± 0.27049 dB MAE, 0.94010 ± 0.00235 binary ROC-AUC and 81.39754 ± 0.24983% conditional type accuracy. Phase 2 recorded no RMSE. MAE alone cannot recover it.

### Who chose the loss weights?

A 12-pair grid maximized mean best validation score across three seeds. The score adds modulation accuracy and anomaly F1 and subtracts 0.025 times MAE in dB. SNR weight 0.5 and binary weight 1 won. The type weight remained 1. SNR uses units of 20 dB. Only normals supervise modulation and SNR, while true anomalies supervise type.

### How large was negative transfer?

Modulation-only accuracy was 58.70202 ± 0.21552%. Adding SNR changed it by -0.30808 ± 0.36374 pp. All heads changed it by -3.86869 ± 0.32117 pp against modulation only. These are paired differences on the same seeds. Removing residual additions changed accuracy by 0.15152 ± 1.05855 pp against all heads.

### Does the FFT explain recovery?

Isolation alone gained 3.28788 ± 0.42424 pp. The FFT added 0.63131 ± 0.50008 pp with isolation fixed. Together they gained 3.91919 ± 0.73876 pp over all heads, but binary F1 fell from 0.73614 ± 0.00563 to 0.36922 ± 0.01380. The service retains the shared model for fault detection.

### Why leave blind CFO correction off?

The fourth-power FFT divides an interpolated peak by four. Range is sufficient at ±0.01 cycles/sample, but short noisy frames and waveforms lacking a strong line can give a false peak. The full corrected pipeline changed accuracy by -7.74747 ± 0.93084 pp and lost in every bin.

### Did calibration work?

Temperature 1.13164 ± 0.06462 reduced mean deterministic ECE from 0.01539 ± 0.00302 to 0.01453 ± 0.00056. With 20 dropout draws ECE increased from 0.02008 ± 0.00375 to 0.02585 ± 0.00252. Batch normalization stays fixed. Temperature optimized deterministic validation NLL. A mixture needs separate validation.

### Can I claim 90% accuracy?

Only for accepted normals in this test. We divide the maximum mean probability by one plus SNR spread in dB divided by five. Validation chose threshold 0.39333 ± 0.01528. Test accuracy was 91.06372 ± 0.42079% at 44.27778 ± 1.00382% coverage. Unconditional E1 accuracy was 54.83333 ± 0.53160%. The gate deferred 80.95688 ± 0.42580% of anomalies before any rules.

### Why did good QPSK go to review?

The [demo](../results_paper/phase3/service.json) returned QPSK but confidence 0.37480 fell below 0.39. All normal demos triggered rule 6. The other two top labels were wrong. Demo behavior alone cannot establish error rates.

### Are rules another anomaly model?

The binary head detects faults and the type head names one of five supervised classes. Rule 1 rejects invalid input. Rules 2–4 can also trigger from spectral concentration, clipping or impulsiveness above validation percentiles. Rule 5 covers trained OFDM and chirp examples. Review comes next, then three SNR tiers. This priority can suppress a confident label. Novel-fault recall remains unknown.

### Do more windows solve low SNR?

On 3,520 matched frames, low-tier accuracy rose from 29.20455 ± 0.45098% to 44.24242 ± 1.04973%. We used independent frames of equal class and SNR. Correlation in real recordings could reduce that gain.

### Why test both transfer directions?

Two-head accuracy was 40.52626 ± 1.66244% from simulation to RadioML and 25.85354 ± 1.82884% in reverse. Pooled training reached 56.69192 ± 0.58688% and 61.99697 ± 0.11527% respectively on simulated and RadioML targets. Both datasets are generated. Receiver testing remains essential.

### Was the test set untouched?

Earlier exploratory scripts exposed test scores. The hardened study froze choices before one evaluation per checkpoint and target. Calibration used a separately frozen pass. A fresh external holdout would strengthen independence.

### Is CPU inference real time?

The [benchmark](../results_paper/phase2/cpu_benchmark.json) timed ten warmed requests with 20 draws. Median, P95 and maximum were 10.306, 13.144, 14.495 ms for one frame and 68.756, 81.552, 83.828 ms for 100. These figures exclude transfer, parsing and serialization. Real-time suitability depends on capture rate and latency budget.

### How does the SNR objective differ from Zheng et al.?

S. Zheng et al., "[Deep Learning-Based SNR Estimation](https://doi.org/10.1109/OJCOMS.2024.3436640)," *IEEE Open Journal of the Communications Society*, vol. 5, pp. 4778-4796, 2024, formulate SNR estimation as classification. Our joint model regresses SNR divided by 20 on normal frames using Smooth L1 loss. We multiply the prediction by 20 to recover dB. The three-seed all-heads MAE was 3.15 ± 0.27 dB. Different datasets and objectives preclude a direct performance ranking.
