# Claim-to-evidence matrix

Paths are relative to this directory. Confirmation is limited to independent simulated data.

| status | claim | artifact | filter or metric | boundary |
|---|---|---|---|---|
| Historical | Raw-frame recognition and SNR error | [../phase2/summary.csv](../phase2/summary.csv) | E1 all simulated accuracy, mae_db, roc_auc and f1 | Normal classification 54.83%, SNR MAE 3.15 dB, anomaly AUC 0.940 |
| Historical | Task and isolation trade-off | [../phase3/publication_metrics.csv](../phase3/publication_metrics.csv) | all_delta, grad_only_delta, fft_toggle_delta, fft_vs_all, fft_toggle_f1 | Isolation explains most historical recovery, causal gradient pathway unresolved |
| Historical | Training source dependence | [../phase3/publication_metrics.csv](../phase3/publication_metrics.csv) | sim_snr_radioml_accuracy, radio_snr_simulated_accuracy, mixed_delta_simulated and mixed_delta_radioml | Both transfer directions lose accuracy |
| Historical | E6 channel and CFO dependence | [../phase2/summary.csv](../phase2/summary.csv) | E6, channel and CFO strata | Conditional signals from the simulated test distribution |
| Historical | Frozen calibration and independent-frame proxy | [../phase3/publication_metrics.csv](../phase3/publication_metrics.csv) | cal_* and low_1 through high_16 | Proxy uses independent frames |
| Historical | Validation-only pilot | [master_results_table.csv](master_results_table.csv) | development_policies and development_decision_counts, all | Preliminary comparisons, reused validation labels |
| Historical | Baseline accuracy increases at positive SNR | [baseline_parity.csv](baseline_parity.csv) | overall, 0-18, 8-12. CCLDNN citation 2 in literature_manifest.json | Comparable trend only |
| Inconclusive | Head-to-head parity or superiority to CCLDNN | [baseline_parity.csv](baseline_parity.csv) | params and split | No matched split or training budget |
| Independently Confirmed | New simulated groups isolated from calibration | [confirmation_4026/partition.json](confirmation_4026/partition.json) | duplicates, overlap, n, normalized_sha256 and protocol.sha256 | Local precommitment with shared simulator |
| Independently Confirmed | First-window confidence trade-off | [confirmation_4026/selective.csv](confirmation_4026/selective.csv) | tier all, target 0.9, accuracy, coverage, incorrect_rate, aurc | Deterministic coverage higher and conditional accuracy lower than joint |
| Independently Confirmed | Uncertainty conditional on fitted checkpoints | [confirmation_4026/intervals.csv](confirmation_4026/intervals.csv) | det_minus_joint_coverage and det_minus_joint_accuracy | 1,000 paired stratified draws |
| Inconclusive | General ranking superiority or statistical equivalence | [paired.csv](paired.csv) | fixed_rank accuracy and selective AURC, det minus joint | Only three seeds and no equivalence margin |
| Independently Confirmed | Target shortfalls occur | [confirmation_4026/selective.csv](confirmation_4026/selective.csv) | 2026, tier all, target 0.9, det and joint_mc_det_T | Neither score guarantees a target on unseen data |
| Independently Confirmed | Lower mean calibration error with direct mixture temperature | [confirmation_4026/calibration.csv](confirmation_4026/calibration.csv) | tier all, mc_mix_T vs mc, ece, brier and nll | Descriptive mean ECE only |
| Inconclusive | Reliable MC log-loss improvement | [confirmation_4026/intervals.csv](confirmation_4026/intervals.csv) | direct_minus_raw_nll, direct_minus_detT_nll | Both intervals include zero |
| Independently Confirmed | Continuous prefixes improve normal accuracy | [confirmation_4026/windows.csv](confirmation_4026/windows.csv) | joint_mc W1 vs W16, accuracy_all, paired gain16 interval | More samples per decision |
| Independently Confirmed | Window aggregation can worsen calibration and recall | [confirmation_4026/windows.csv](confirmation_4026/windows.csv) | joint_mc, ece, recall | Same anomaly control for all three aggregators |
| Inconclusive | Intrinsic classifier improvement from aggregation | [confirmation_4026/windows.csv](confirmation_4026/windows.csv) | probability, mean_logits and joint_mc at W16 | Observation budget changed |
| Independently Confirmed | Trained versus unfamiliar detection gap | [confirmation_4026/binary.csv](confirmation_4026/binary.csv) | W1 mc_gate scopes seen and novel, auc, pr, recall | Four specific unfamiliar families |
| Independently Confirmed | High unfamiliar 4FSK false acceptance | [confirmation_4026/families.csv](confirmation_4026/families.csv) | rules, family 4FSK, accepted at W1 and W16 | Review and alarm counted separately |
| Inconclusive | General open-set reliability or receiver safety | [confirmation_4026/families.csv](confirmation_4026/families.csv) | unfamiliar families, accepted by SNR | No held-out receivers or broad family population |
| Independently Confirmed | Rules reduce faulty accepts with higher healthy alarms | [confirmation_4026/diagnosis.csv](confirmation_4026/diagnosis.csv) | mc_gate versus rules W1 and W16, fault_accepted and healthy_fpr | Challenge composition differs from development |
| Independently Confirmed | Stochastic cutoff moves operating point | [confirmation_4026/diagnosis.csv](confirmation_4026/diagnosis.csv) | rules_refit vs rules and mc_refit vs mc_gate | No production change |
| Independently Confirmed | Incremental rule effects | [confirmation_4026/diagnosis.csv](confirmation_4026/diagnosis.csv) | skip2 through skip6 vs rules and rule_1 through rule_9 | Conditional on priority and fallback |
| Independently Confirmed | Decision replay agrees with service logic | [confirmation_4026/parity.csv](confirmation_4026/parity.csv) | disagreements at W1 and W16 | Cached outputs, excluding request RNG differences |
| Exploratory | Strong auxiliary gradients and conflict at convergence | [probes/gradients.csv](probes/gradients.csv) | shared.0 and stem, norm, share, negative | Training subset in eval mode |
| Inconclusive | Gradient opposition caused historical accuracy loss | [probes/gradients.csv](probes/gradients.csv) | all, sim_snr, grad_only | No training trajectories or causal intervention |
| Exploratory | Training sources differ in bandwidth and phase statistics | [probes/signal.csv](probes/signal.csv) | bandwidth, phase_resultant, frequency_sd by label and tier, ks, js_bits, w1 | Balanced samples with local RadioML archive |
| Exploratory | RadioML model has largest standardized domain shift | [probes/embedding.csv](probes/embedding.csv) | label all, tier all, standardized and mmd2 | Checkpoint-specific scales and bandwidth |
| Exploratory | Source imbalance | [probes/counts.json](probes/counts.json) | normal, fault, radio and mixed config train_frames | 5 to 1 on eligible normals |
| Exploratory | Lower deterministic CPU cost | [latency-20261229T105844Z-f26561c5/latency.csv](latency-20261229T105844Z-f26561c5/latency.csv) | score_det versus score_mc20 W1, network and complete_analysis | Single host, random inputs, eight warm-ups and 50 repetitions |
| Exploratory | End-to-end timing budget | [timing_control/latency.csv](timing_control/latency.csv) | analysis_det, analysis_mc, http_det, http_mc | Private timing clone under variable load |
| Exploratory | Invalid uploads rejected | [latency-20261229T105844Z-f26561c5/invalid.json](latency-20261229T105844Z-f26561c5/invalid.json) | rule 1 and 422 | Three synthetic fixtures only |
