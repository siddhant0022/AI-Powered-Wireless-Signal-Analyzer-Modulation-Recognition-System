# Uncertainty-Aware Multi-Task Learning for Wireless Signal Diagnosis: Selective Recognition, Anomaly Detection, and Cross-Dataset Generalization

**Siddhant Gupta, Shreyash Dwivedi, Ankit Tirkey**<br>
Advisor: Dr. Deepika Rajpoot<br>
Department of VLSI and Communication Technology (ECE-ACT), Galgotias College of Engineering and Technology, Greater Noida, India

This research was conducted as part of the B.Tech capstone project *AI-Powered Wireless Signal Analyzer and Modulation Recognition System* at Galgotias College of Engineering and Technology.

## Abstract

A 128-sample radio frame can contain too little evidence for a reliable modulation label. We evaluated a residual network that also estimates signal-to-noise ratio (SNR) and identifies five simulated faults. On normal simulated test frames, modulation accuracy was 54.83 ± 0.53% across three training seeds. Binary anomaly ROC-AUC was 0.940 ± 0.002. A validation-selected confidence gate retained 44.28 ± 1.00% of normal frames at 91.06 ± 0.42% accuracy. A two-task RadioML model achieved 62.68 ± 0.20% in domain and 25.85 ± 1.83% on simulated frames. In a separate frozen simulation, deterministic confidence covered 46.08% at 90.07% accepted accuracy, compared with 44.70% at 91.01% for joint confidence. Longer recordings improved recognition but worsened calibration. Diagnostic rules reduced accepted faults while raising healthy false alarms.

**Index Terms** — Automatic modulation classification, signal diagnostics, selective prediction, uncertainty calibration.

## I. Introduction

**Problem statement**

Given a short baseband I/Q frame of shape (2, 128), how can one system jointly recognize modulation, estimate continuous SNR, diagnose physical-layer faults and use calibrated confidence to abstain when a label is unreliable?

The primary architectural base is the one-dimensional residual CNN for raw I/Q by T. J. O'Shea, T. Roy and T. C. Clancy (2018). The CCLDNN of Z. He and X. Zeng (2024) is the RadioML 2016.10A benchmark reference.

A closed-set classifier labels even a clipped or unfamiliar signal. For a clipped capture, an operator may need a gain warning more than a modulation label.

We combine eleven-class recognition, continuous SNR and two anomaly heads. A seven-arm study separates gradient isolation from spectral features. We test bidirectional transfer and validation-selected abstention, then integrate model scores and signal checks into an inspectable browser interface.

## II. Related Work

O'Shea et al. [1] studied radio classification with simulated and over-the-air data. Our cross-source tests isolate transfer between two generated corpora and leave receiver validation open. He and Zeng [2] combine complex-valued processing, bidirectional recurrence and attention in CCLDNN. Zheng et al. [3] cast SNR estimation as classification. Our SNR head instead predicts a continuous value alongside modulation. Our controlled comparison holds convolutional widths fixed while changing auxiliary supervision.

Thakur and Imtiaz [4] study binary transformer detection of BPSK under RF impairments and mixtures. Here the binary target is the presence of a simulated fault. Different labels, channel models and splits preclude a direct ranking. We use temperature scaling following Guo et al. [5] and dropout sampling motivated by Gal and Ghahramani [6]. Their combination requires an empirical check because averaging probabilities changes the predictor.

Reviews of deep and conventional AMC [7,8] and a comparative AWGN study of SNR estimators [9] motivate separate checks of classification and regression. Efficient CNNs [10], expert-assisted open-set recognition [11], spectrum anomaly detection [12] and SNR-conditioned feature fusion [13] address complementary parts of this problem. Transfer research [14] and GNU Radio dataset generation [15] motivate explicit source controls. Multi-task studies couple modulation with signal class [16] or interference detection with identification [17]. Our question is whether extra stochastic computation or diagnostic rules improve decisions on the same short observations when the confidence targets are set in advance.

In Table I, a dash denotes an unestablished capability. Calibration is post-hoc. Joint SNR requires simultaneous modulation and SNR outputs.

**Comparative literature matrix**

| Study | Architecture | Data | Joint SNR | Faults | Calibration | Rules/UI |
| --- | --- | --- | --- | --- | --- | --- |
| O'Shea et al. [1] (2018) | Residual CNN | Simulation and over-the-air | — | — | — | — |
| He and Zeng [2] (2024) | CCLDNN with attention | RadioML 2016.10A | — | — | — | — |
| Zheng et al. [3] (2024) | CNN classification | Simulated channels | SNR only | — | — | — |
| Thakur and Imtiaz [4] (2026) | Binary transformer | RadioML 2018.01A | — | — | — | — |
| Proposed system | Residual 1D CNN | Simulation and RadioML 2016.10A | Yes | Binary + five types | Temperature and MC audit | Nine rules, web UI |

## III. Dataset & Baseband Signal Model

### Channel order and normalization

Let N = 128, with sample indices from 0 through N−1. The simulator rotates a clean complex waveform before filtering. Normalized CFO is uniform over ±0.01 cycles per sample. The independent initial phase is uniform over one turn. Define average power and the rotated sequence by

$$
P(x)=\frac1N\sum_{n=0}^{N-1}|x_n|^2,\quad u_n=x_n e^{j(2\pi\Delta f n+\phi)}.\tag{1}
$$

For the additive white Gaussian noise (AWGN) branch set v = u. The fading branch uses a centered three-tap convolution with zero extension. For independent standard normal draws G and H,

$$
\begin{aligned}d_\ell&=\frac{e^{-\ell}}{\sum_{k=0}^2e^{-k}},\quad h_\ell=\sqrt{d_\ell/2}(G_\ell+jH_\ell),\\ v_n&=\sum_{\ell=0}^2h_\ell u_{n+1-\ell}.\end{aligned}\tag{2}
$$

Given nominal SNR s in dB, independent standard normal noise components yield the received samples

$$
y_n=\frac{v_n}{\sqrt{P(v)}+10^{-12}}+\sqrt{\frac{10^{-s/10}}2}(G'_n+jH'_n).\tag{3}
$$

Let r denote the received sequence after any fault injection. Dataset cleaning retains finite frames with RMS above the specified floor and stores two real channels. The service uses a stricter power floor.

$$
\begin{aligned}z_n&=\frac{r_n}{\sqrt{P(r)}},\quad P(z)=1,\\ &\begin{cases}\sqrt{P(r)}>10^{-6}&\text{archive},\\P(r)>10^{-6}&\text{service}.\end{cases}\end{aligned}\tag{4}
$$

### Fault construction and quality labels

The first three generators act on y after noise addition. A tone with nominal jammer-to-signal ratio J in dB has independent uniform frequency and phase. The amplitude refers to the unit-power signal before receiver noise.

$$
\begin{aligned}r_n&=y_n+10^{J/20}e^{j(2\pi f_j n+\theta)},\\ J&\sim U(0,10),\ f_j\sim U(-0.45,0.45),\ \theta\sim U(0,2\pi).\end{aligned}\tag{5}
$$

For clipping, define the component peak a and saturation function D. Each frame shares one random limit across both channels.

$$
\begin{aligned}a&=\max_n\max(|\Re y_n|,|\Im y_n|),\quad L=c_l a,\\ c_l&\sim U(0.25,0.60),\quad D(t)=\min(L,\max(-L,t)),\\r_n&=D(\Re y_n)+jD(\Im y_n).\end{aligned}\tag{6}
$$

Impulses share a probability and amplitude per frame, with independent masks and Gaussian components across samples.

$$
\begin{aligned}r_n&=y_n+A b_n(G_n+jH_n),\quad b_n\sim{\rm Bernoulli}(p),\\p&\sim U(0.03,0.10),\quad A\sim U(4,10).\end{aligned}\tag{7}
$$

The other two classes replace the transmitted waveform before channel processing. For OFDM, independent integers q are uniform on 0 through 3. A random crop spans concatenated 16-sample blocks without a cyclic prefix. For block b and offset m from 0 through 15,

$$
x_{16b+m}=\frac14\sum_{k=0}^{15}e^{j(\pi q_{bk}/2+\pi/4)}e^{j2\pi km/16}.\tag{8}
$$

The chirp sweeps from a uniform negative starting frequency toward a uniform positive endpoint specified at sample N.

$$
\begin{aligned}x_n&=\exp\left[j2\pi\left(f_0n+\frac{f_1-f_0}{2N}n^2\right)\right],\\ f_0&\sim U(-0.4,0),\quad f_1\sim U(0,0.4).\end{aligned}\tag{9}
$$

Quality uses the nominal SNR in the archive and the estimated SNR in the service. The same boundaries apply to both.

$$
Q(s)=\begin{cases}\text{Poor}&s<0,\\\text{Fair}&0\le s<10,\\\text{Good}&s\ge10.\end{cases}\tag{10}
$$

**Simulated dataset and anomaly specification**

| Field | Archive or generation details |
| --- | --- |
| Frames | 51,500 total, 44,000 normal and 7,500 anomalous. Each frame has 2 × 128 real values. |
| 11 classes | BPSK, QPSK, 8PSK, QAM16, QAM64, PAM4, GFSK, CPFSK, WBFM, AM-DSB, AM-SSB. |
| Normal grid | 100 per class, SNR and channel. 20 SNRs from -20 to +18 dB in 2 dB steps. AWGN or three-tap Rayleigh. |
| Quality | Poor 25,661, Fair 12,853, Good 12,986. |
| Tone (1,500) | Continuous jammer with 0–10 dB nominal JSR. |
| Clip (1,500) | Component saturation at 25–60% of peak. |
| Impulse (1,500) | Bernoulli probability 0.03–0.10, scale 4–10. |
| OFDM (1,500) | 16 QPSK subcarriers, no cyclic prefix. |
| Chirp (1,500) | Linear sweep across zero frequency. |
| Partition | 36,100 train, 7,741 validation, 7,659 test. |
| 12 checks passed | Shape, finiteness, power, ID range, SNR bounds, modulation inventory, fault inventory, flag consistency, unknown-ID eligibility, split partition, quality mapping and balance. |

Table II counts all quality labels, including anomalies. The nominal SNR does not include injected interference power. RadioML 2016.10A conversion maps class names to the same IDs, normalizes I/Q and retains SNR. Its 220,000 frames split into 154,000 training, 33,000 validation and 33,000 test examples. RadioML contributes no fault supervision.

## IV. Proposed System Architecture

### Shared representation and masked objectives

Table III gives the four-head reference. Each residual block applies a same-width convolution, batch normalization (BN), ReLU, a second convolution and BN, then adds the input before the final ReLU. All convolutions preserve length, omit bias and use unit stride. Pooling halves the time axis.

**MultiTaskCNN reference and training settings**

| Stage | Operation | Output per frame |
| --- | --- | --- |
| Input | I/Q channels | 2 × 128 |
| Stem | Conv 2 → 32, kernel 7, BN, ReLU | 32 × 128 |
| Block 1 | Two kernel-5 convolutions | 32 × 128 |
| Pool 1 | Max, size and stride 2 | 32 × 64 |
| Transition | Conv 32 → 64, kernel 5, BN, ReLU | 64 × 64 |
| Block 2 | Two kernel-5 convolutions | 64 × 64 |
| Pool 2 | Max, size and stride 2 | 64 × 32 |
| Transition | Conv 64 → 128, kernel 3, BN, ReLU | 128 × 32 |
| Block 3 | Two kernel-3 convolutions | 128 × 32 |
| Pool 3 | Max, size and stride 2 | 128 × 16 |
| Readout | Global mean and max, concatenate | 256 |
| Shared | Dense 256 → 128, ReLU, Dropout(0.3) | 128 |
| Modulation | Linear 128 → 11 | 11 logits |
| SNR | Linear 128 → 64, ReLU, linear 64 → 1 | 1 scaled SNR |
| Detection | Linear 128 → 1 | 1 logit |
| Type | Linear 128 → 5 | 5 logits |
| Parameters | Trainable reference total | 229,522 |
| Optimizer | Adam, fixed LR 0.001, decay 0.0001 | Batch 256 |
| Training | Seeds 2026, 2027 and 2028 | 60 epochs |
| Weights | Mod, SNR, binary, type | 1, 0.5, 1, 1 |

Let B be a minibatch, M its normal indices and A its anomaly indices. Angle brackets denote the mean over a specified subset, defined as zero for an empty mask. Write CE for cross-entropy on logits. Modulation logits z, normalized SNR output u and type logits t yield

$$
\begin{aligned}L_m&=\langle {\rm CE}(z_i,y_i)\rangle_M,\\L_s&=\langle \rho(u_i-s_i/20)\rangle_M,\\ \rho(e)&=\begin{cases}e^2/2&|e|<1,\\|e|-1/2&\text{otherwise},\end{cases}\\ L_t&=\langle {\rm CE}(t_i,d_i-1)\rangle_A.\end{aligned}\tag{11}
$$

Here y denotes the class index and d is the stored fault ID from 1 to 5. The binary logit gives sigmoid probability q. The positive weight w is the ratio of normal to anomalous training counts. For binary labels a,

$$
L_b=-\langle w a_i\log q_i+(1-a_i)\log(1-q_i)\rangle_B.\tag{12}
$$

$$
\begin{aligned}\mathcal L_{\rm total}&=L_m+\lambda_{\rm snr} L_s+\lambda_{\rm anom} L_b+L_t,\\(\lambda_{\rm snr},\lambda_{\rm anom})&=(0.5,1).\end{aligned}\tag{13}
$$

The grid search selected one weight pair by averaging validation scores over seeds. The isolation control stops auxiliary gradients at the shared dropout output. The FFT variant adds a 64-dimensional projection of a shifted orthonormal FFT after log-one-plus magnitude and layer normalization. This produces 192 auxiliary inputs and leaves the modulation head unchanged.

### Optional blind carrier correction

For a normalized frame z, let M = 1,024 denote FFT length and t the smallest positive normal floating-point value. Scale before taking the fourth power. The peak search uses magnitude and wraps neighboring indices modulo M.

$$
\begin{aligned}a&=\max(t,\max_n |z_n|),\\D_k&=\left|\sum_{n=0}^{127}(z_n/a)^4e^{-j2\pi kn/M}\right|,\quad k_0=\arg\max_k D_k.\end{aligned}\tag{14}
$$

Set L, P and R to the left, peak and right magnitudes. With machine epsilon in the denominator, the fitted offset in bins is

$$
\delta=\operatorname{clip}_{[-0.5,0.5]}\left(\frac{R-L}{2\max(2P-L-R,\epsilon)}\right).\tag{15}
$$

$$
\begin{aligned}\widehat{\Delta f}&=\frac14\left[\left(\frac{k_0+\delta}{M}+\frac12\right)\bmod 1-\frac12\right],\\ z'_n&=z_n\exp(-j2\pi\widehat{\Delta f}\,n).\end{aligned}\tag{16}
$$

The estimate lies in the half-open interval from -0.125 to +0.125 cycles/sample. This range covers the simulated CFO, although weak fourth-power lines can give spurious peaks. Initial phase remains unknown.

### Temperature, dropout and calibration scores

For deterministic modulation logits z on validation normals V, optimize log temperature with bounded scalar minimization. The implementation compares the interior result, both endpoints and log temperature zero, keeping the smallest NLL.

$$
\begin{aligned}p_i(T)&=\operatorname{softmax}(z_i/T),\\ T^*&=\exp\left(\arg\min_{|t|\le\log100}\langle-\log p_{i,y_i}(e^t)\rangle_V\right).\end{aligned}\tag{17}
$$

The deterministic encoder runs once per batch. With BN frozen, R = 20 dropout masks at probability 0.3 feed all heads. Each stochastic SNR output u is converted to dB before computing its population spread. Omitting the frame index,

$$
\begin{aligned}\bar p&=R^{-1}\sum_{r=1}^R\operatorname{softmax}(z^{(r)}/T^*),\\ \mu_s&=R^{-1}\sum_r20u^{(r)},\quad \sigma_s^2=R^{-1}\sum_r(20u^{(r)}-\mu_s)^2.\end{aligned}\tag{18}
$$

Predictive entropy in nats can be derived from this distribution, taking zero log zero as zero. We give the definition for interpretation only. The implementation neither logs entropy nor uses it for routing.

$$
H(\bar p)=-\sum_{c=1}^{11}\bar p_c\log\bar p_c.\tag{19}
$$

$$
\begin{aligned}C_{\rm mod}&=\max_c\bar p_c,\quad C_{\rm snr}=(1+\sigma_s/5)^{-1},\\ C&=C_{\rm mod} C_{\rm snr}.\end{aligned}\tag{20}
$$

The fixed 5 dB scale halves the SNR factor at that spread. C ranks frames. For calibration metrics use the class distribution p directly, either deterministic or averaged. On n normal examples set confidence g to the maximum class probability and h to the indicator of a correct top label. The 15 equal-width bins include confidence one in the final bin.

$$
\begin{aligned}B_b&=\{i:\min(\lfloor15g_i\rfloor,14)=b\},\quad b=0,\ldots,14,\\{\rm ECE}&=\sum_{b:\,|B_b|>0}\frac{|B_b|}{n}\left|\langle h_i-g_i\rangle_{B_b}\right|.\end{aligned}\tag{21}
$$

$$
{\rm Brier}=\frac1n\sum_{i=1}^n\sum_{c=1}^{11}(p_{ic}-{\bf1}\{y_i=c\})^2.\tag{22}
$$

Reported NLL averages the negative natural logarithm of the correct-class probability with a floating-point lower bound. The Brier score sums across classes before averaging examples.

### Selective prediction and recording aggregation

For normal indices in the evaluated split define the accepted set below. Accuracy is undefined for an empty set.

$$
\begin{aligned}A_\tau&=\{i:C_i\ge\tau\},\quad {\rm Cov}(\tau)=|A_\tau|/n,\\{\rm Acc}_{\rm sel}(\tau)&=|A_\tau|^{-1}\sum_{i\in A_\tau}h_i.\end{aligned}\tag{23}
$$

$$
\tau^*=\min\arg\max_{\substack{\tau\in\{0.10,0.11,\ldots,0.95\}\\ |A_\tau|>0,\ {\rm Acc}_{\rm sel}(\tau)\ge0.90}}{\rm Cov}(\tau).\tag{24}
$$

Only validation normals enter threshold selection. If no candidate qualifies, the implementation records failure and uses 0.95. All three validation seeds found feasible points. We report test coverage and selective accuracy at each frozen threshold.

Across W complete windows the service averages probabilities and SNR means. It combines within-window spread and between-window variation before applying the same confidence formula.

$$
\begin{aligned}p_W&=W^{-1}\sum_w\bar p_w,\quad \mu_W=W^{-1}\sum_w\mu_{s,w},\\ \sigma_W^2&=W^{-1}\sum_w[\sigma_{s,w}^2+(\mu_{s,w}-\mu_W)^2],\\C_W&=\max_c p_{W,c}/(1+\sigma_W/5).\end{aligned}\tag{25}
$$

Disagreement can reduce the top probability, and SNR variability can reduce the second factor. Additional windows therefore need not increase confidence. The recording label is the largest component of the averaged probability vector before fault suppression.

### Signal measurements and decision priority

On each normalized window define shifted spectral power and the linear spectral peak-to-average ratio. The signed peak bin for the recording comes from the mean power spectrum.

$$
\begin{aligned}P_k&=\left|\frac1N\sum_{n=0}^{N-1}z_ne^{-j2\pi(k-N/2)n/N}\right|^2,\\ {\rm PAPR}_f&=\frac{\max_k P_k}{N^{-1}\sum_k P_k}.\end{aligned}\tag{26}
$$

For the envelope a, compute central moments using population means. A near-constant envelope returns a neutral sentinel.

$$
\begin{aligned}a_n&=|z_n|,\quad m_j=N^{-1}\sum_n(a_n-\bar a)^j,\\K&=\begin{cases}m_4/m_2^2-3&m_2>10^{-12},\\0&\text{otherwise}.\end{cases}\end{aligned}\tag{27}
$$

Clipping counts sample times where either component approaches the frame peak. A simultaneous excursion in I and Q counts once.

$$
\begin{aligned}b_n&=\max(|\Re z_n|,|\Im z_n|),\\F&=N^{-1}\sum_n{\bf1}\{b_n\ge0.99\max_m b_m\}.\end{aligned}\tag{28}
$$

For each feature D, fit its 99th percentile on 6,600 validation normals. The service compares the recording median with the full-precision reference using strict inequality.

$$
\operatorname{flag}(D)={\bf1}\{\operatorname{median}_w D_w>Q_{0.99}(D_V)\}.\tag{29}
$$

The API averages sigmoid anomaly probabilities over draws and windows. At or above the binary cutoff, it selects the largest averaged type probability. Table IV shows the first matching rule for seed 2026. Values are rounded for display. Rules 2 through 5 replace the reported modulation with UNKNOWN. Rule 6 preserves the tentative label. React presents the measurements and recommended action.

**Validation-calibrated thresholds and deterministic priority engine for seed 2026**

| Rule | First matching condition | Status | Operator action |
| --- | --- | --- | --- |
| 1 | Input error or nonfinite SNR, confidence or threshold | Invalid | Recapture at least 128 finite samples with usable power. |
| 2 | Tone label or spectral PAPR > 97.42× | Anomaly | Inspect the peak bin, notch the tone or change channel. |
| 3 | Clipping label or clipping fraction > 1.56% | Anomaly | Reduce RF or IF gain or increase attenuation. |
| 4 | Impulse label or excess kurtosis > 2.79 | Anomaly | Check switching transients, blank impulses or apply a median filter. |
| 5 | OFDM or chirp label | Anomaly | Inspect the wideband spectrum and signal protocol. |
| 6 | Joint confidence < 0.39 | Needs Review | Acquire more windows or improve link margin. |
| 7 | Estimated SNR < 0 dB | OK (Low SNR) | Average windows or improve received signal power. |
| 8 | Estimated SNR from 0 to below 10 dB | OK | Use coherent demodulation with error correction. |
| 9 | Estimated SNR ≥ 10 dB | OK | Proceed with demodulation and constellation recovery. |
| Gate | Mean binary probability ≥ 0.814 enables the type label. | Before rule 2 | Diagnostic flags can independently trigger rules 2–4. |

## V. Experimental Protocol & Reproducibility

For each of seeds 2026, 2027 and 2028 we trained for 60 epochs using Adam, batches of 256, learning rate 0.001, weight decay 0.0001 and random phase augmentation. Validation selected the maximum-F1 binary cutoff and the earliest epoch maximizing the following score, omitting unavailable terms and expressing accuracy as a fraction.

$$
S=A_{\rm mod}-0.025\,{\rm MAE}_{\rm dB}+F_1.\tag{30}
$$

We crossed SNR weights 0.1, 0.25, 0.5 and 1 with binary weights 0.25, 0.5 and 1. The highest mean validation score selected the shared weights. The two-head baseline uses unit SNR weight. The study produced 60 fits and 27 frozen models. Hashes and start records identify 36 checkpoint-target pairs. Each pair had one test traversal. The subsequent calibration study froze its own parameters before one separate stochastic evaluation per seed.

Early exploratory scripts compared candidates on test results before the protocol was hardened. The current selection uses validation exclusively, but prior exposure limits independence. We report equal-weight seed means and sample standard deviations on fixed splits. These describe training variability only. All contrasts use within-seed differences.

## VI. Results & Discussion

Tables V and VI summarize the simulated results. E1 measures modulation and SNR on 6,600 normal test frames. Binary detection uses all 7,659 frames. Five-type accuracy is the confusion-matrix trace divided by 1,059 true anomalies, including binary misses. It measures the type head independently of the detector. Phase 2 logged absolute errors only. RMSE cannot be recovered from MAE.

**E1 simulated reference**

| Metric | Mean ± sample SD |
| --- | --- |
| Accuracy (%) | 54.83 ± 0.53 |
| Below 0 dB (%) | 29.10 ± 0.15 |
| 0–9 dB (%) | 78.42 ± 0.83 |
| ≥10 dB (%) | 82.71 ± 1.73 |
| SNR MAE (dB) | 3.15 ± 0.27 |
| Binary ROC-AUC | 0.940 ± 0.002 |
| Binary F1 | 0.736 ± 0.006 |
| Five-type accuracy (%) | 81.40 ± 0.25 |

The SNR profile in Fig. 1 shows why overall accuracy alone is insufficient. Half the normal frames fall below 0 dB. Detection also varies by fault. OFDM has the lowest binary recall, so type accuracy alone overstates the ability to flag this waveform.

**E1 binary recall by true fault (%)**

| Fault | Recall |
| --- | --- |
| Tone | 67.16 ± 0.49 |
| Clipping | 80.27 ± 4.23 |
| Impulse | 77.94 ± 0.76 |
| OFDM | 32.60 ± 6.08 |
| Chirp | 64.00 ± 1.54 |

![E1 modulation accuracy by simulated SNR across seeds.](../results_paper/phase2/figures/E1_accuracy.png)

*E1 modulation accuracy by simulated SNR across seeds.*

**E2–E4 two-head transfer and mixed training**

| Train → test | Accuracy (%) | MAE (dB) |
| --- | --- | --- |
| Sim → Sim | 58.39 ± 0.44 | 2.67 ± 0.45 |
| RML → Sim | 25.85 ± 1.83 | 7.35 ± 0.32 |
| Both → Sim | 56.69 ± 0.59 | 4.22 ± 0.20 |
| Sim → RML | 40.53 ± 1.66 | 5.21 ± 0.30 |
| RML → RML | 62.68 ± 0.20 | 3.72 ± 0.18 |
| Both → RML | 62.00 ± 0.12 | 3.70 ± 0.08 |

Table VII compares both target domains. E2 reaches 93.01 ± 0.11% at nonnegative SNR on RadioML (RML). E3 shows asymmetric transfer loss. The simulated reference here excludes anomalies to align supervision. E4 concatenates eligible training sets and validates on their union. Against each matched single-source baseline, mixed training changes simulated accuracy by -1.70 ± 0.93 and RadioML accuracy by -0.68 ± 0.16 percentage points (pp). Pooling reduces dependence on knowing the source while sacrificing some in-domain accuracy.

**E5 accuracy and paired changes in percentage points**

| Arm | Accuracy (%) | Reference | Change (pp) |
| --- | --- | --- | --- |
| Mod | 58.70 ± 0.22 | — | — |
| Mod + SNR | 58.39 ± 0.44 | Mod | -0.31 ± 0.36 |
| All | 54.83 ± 0.53 | Mod | -3.87 ± 0.32 |
| Plain | 54.98 ± 0.84 | All | 0.15 ± 1.06 |
| Isolated | 58.12 ± 0.16 | All | 3.29 ± 0.42 |
| Isolated + FFT | 58.75 ± 0.35 | Isolated | 0.63 ± 0.50 |
| Blind CFO | 47.09 ± 0.55 | All | -7.75 ± 0.93 |

**E5 auxiliary tasks**

| Arm | MAE (dB) | ROC-AUC | F1 |
| --- | --- | --- | --- |
| Mod + SNR | 2.67 ± 0.45 | — | — |
| All | 3.15 ± 0.27 | 0.940 ± 0.002 | 0.736 ± 0.006 |
| Plain | 3.06 ± 0.44 | 0.936 ± 0.002 | 0.731 ± 0.003 |
| Isolated | 3.55 ± 0.11 | 0.753 ± 0.003 | 0.366 ± 0.007 |
| Isolated + FFT | 2.40 ± 0.04 | 0.742 ± 0.010 | 0.369 ± 0.014 |
| Blind CFO | 3.17 ± 0.12 | 0.920 ± 0.002 | 0.699 ± 0.007 |

Tables VIII and IX separate task costs. E5 reveals negative transfer when all tasks update the trunk. The plain CNN removes residual additions with little consistent change. Detaching features accounts for most of the modulation recovery. The FFT arm gains 3.92 ± 0.74 pp over All and 0.05 ± 0.50 pp over Mod. Its lower SNR error comes with a large loss in anomaly F1. For a diagnostic application, this trade-off supports retaining the shared all-heads reference.

**E6 accuracy by channel and absolute CFO (% of sampling rate)**

| Subset | Raw accuracy (%) | Corrected (%) |
| --- | --- | --- |
| AWGN | 55.72 ± 0.58 | 47.85 ± 0.38 |
| Rayleigh | 53.94 ± 0.63 | 46.32 ± 0.73 |
| 0–0.2 | 56.55 ± 0.99 | 46.71 ± 0.55 |
| 0.2–0.4 | 57.31 ± 0.73 | 47.95 ± 0.82 |
| 0.4–0.6 | 54.07 ± 0.45 | 46.33 ± 1.53 |
| 0.6–0.8 | 53.06 ± 0.73 | 46.72 ± 0.37 |
| 0.8–1.0 | 53.19 ± 1.84 | 47.77 ± 1.06 |

Table X groups the same simulated normals by channel and offset. E6 uses true absolute offsets only for grouping. Bins include their lower edge and only the last includes its upper edge. Correction hurt in every bin, including the largest offsets. A spurious peak can rotate an otherwise usable signal. Because each arm trains with its own preprocessing, these results measure a pipeline change and do not isolate estimator error.

**Test calibration on normal frames**

| Metric | Before | After |
| --- | --- | --- |
| Fixed ECE | 0.015 ± 0.003 | 0.015 ± 0.001 |
| Fixed NLL | 1.175 ± 0.005 | 1.173 ± 0.004 |
| Fixed Brier | 0.501 ± 0.002 | 0.501 ± 0.002 |
| MC ECE | 0.020 ± 0.004 | 0.026 ± 0.003 |
| MC NLL | 1.184 ± 0.004 | 1.187 ± 0.004 |
| MC Brier | 0.502 ± 0.002 | 0.503 ± 0.002 |

Table XI reports 15-bin ECE, NLL in nats and summed multiclass Brier error per frame. All three means improve slightly for deterministic predictions and worsen for MC. Fitting deterministic logits does not optimize the stochastic mixture.

**Validation settings and confidence-only test decisions**

| Quantity | Mean ± sample SD |
| --- | --- |
| Temperature | 1.13 ± 0.06 |
| Threshold | 0.39 ± 0.02 |
| Normal coverage (%) | 44.28 ± 1.00 |
| Accepted accuracy (%) | 91.06 ± 0.42 |
| Review, all (%) | 59.21 ± 0.92 |
| Review, normals (%) | 55.72 ± 1.00 |
| Review, low SNR normals (%) | 85.42 ± 1.17 |
| Review, all low SNR (%) | 86.21 ± 1.09 |
| Review, anomalies (%) | 80.96 ± 0.43 |

All three historical gates exceeded 90% accuracy on accepted normals while deferring more than half (Table XII and Fig. 2). The 3,821 low-SNR frames overlap the anomaly group. These confidence-only results exclude service rule overrides and give no receiver guarantee.

![Test coverage and accuracy among accepted normals for seed 2026. Validation fixed the operating point.](../results_paper/phase3/s2026/coverage.png)

*Test coverage and accuracy among accepted normals for seed 2026. Validation fixed the operating point.*

**Matched normal-frame accuracy (%) by SNR tier**

| Windows | Low | Medium | High |
| --- | --- | --- | --- |
| 1 | 29.20 ± 0.45 | 78.64 ± 1.31 | 82.61 ± 1.42 |
| 4 | 36.74 ± 1.05 | 83.18 ± 1.20 | 83.94 ± 2.29 |
| 8 | 41.97 ± 2.15 | 83.64 ± 1.57 | 85.45 ± 5.53 |
| 16 | 44.24 ± 1.05 | 83.64 ± 1.82 | 85.45 ± 4.81 |

For Table XIII we averaged probabilities and SNR estimates within non-overlapping groups of identical class and exact SNR. Complete blocks of 16 leave the same 3,520 independent frames at every window count. Tiers follow E1. Low-SNR recognition gains the most. The smaller number of groups at larger window counts increases sampling uncertainty. Continuous captures can have correlated errors, and the single-frame threshold has no multi-window validation.

**Warmed CPU analysis per request (ms)**

| Frames | Median | P95 | Maximum |
| --- | --- | --- | --- |
| 1 | 10.31 | 13.14 | 14.50 |
| 100 | 68.76 | 81.55 | 83.83 |

Table XIV times ten warm calls per size on generated inputs (seed 2026, validation-selected epoch 58). It includes preprocessing, 20 draws, rules and plot arrays but excludes startup, parsing, transport and serialization. All five fault demos suppressed labels. Review caught three normals, one correct QPSK and two errors (QAM16 and low-SNR BPSK).

### Baseline parity comparison

We ran six checkpoints on validation inputs and averaged saved test accuracies over equal SNR bins. The CCLDNN row uses the reported overall and nonnegative-SNR results and the mean of three points from Fig. 6 [2].

| System | Parameters | Overall | 0 to 18 | 8 to 12 |
|---|---:|---:|---:|---:|
| E5 simulated | 220,427 | 58.70 (0.22) | 85.84 (0.07) | 87.85 (0.25) |
| E2 RadioML | 228,748 | 62.68 (0.20) | 93.01 (0.11) | 94.01 (0.19) |
| CCLDNN [2] | 754,459 | 59.90 | over 80 | 81.83 |

Values are percentages (seed SD) by dB band. Both RadioML curves improve at positive SNR. Unmatched splits, training budgets (60 versus 30 epochs) and the distinct E5 corpus preclude a ranking. Our split was 70/15/15.

### Independent simulated confirmation

We sealed code, policies and checkpoints with SHA-256 before confirmation. Seed 3026 provided 1,720 calibration recordings. Normal first windows set mixture temperature and score thresholds. Binary calibration also used known faults. Seed 4026 provided 2,200 normals and 1,080 challenges over 20 SNRs and two channels. No normalized window or recording ID overlapped. Each checkpoint processed all 16 consecutive windows once. First-window comparisons share the same 2,200 normals.

We maximized calibration coverage at 90% accepted accuracy per score, separately from deployment cutoffs. Table XVI reports percentages at the fitted cutoff and at 45% coverage. AURC integrates selective error over coverage.

| Score | Coverage | Accepted | At 45% | AURC |
|---|---:|---:|---:|---:|
| Maximum softmax | 46.08 | 90.07 | 90.84 | 0.165 |
| Scaled maximum | 45.88 | 90.15 | 90.74 | 0.165 |
| MC maximum | 45.53 | 90.55 | 90.74 | 0.165 |
| Joint | 44.70 | 91.01 | 90.61 | 0.166 |

A paired bootstrap resampled recordings within class, channel and SNR, keeping all three fitted models together. Across 1,000 replicates, deterministic minus joint coverage was +1.38 pp (95% interval +0.88 to +1.86). Accepted accuracy changed by -0.94 pp (-1.56 to -0.32). Neither method met the nominal target for every seed. At equal coverage the gap was small. We set no equivalence margin.

Deterministic scaling reduced mean ECE from 0.030 to 0.028. Direct MC mixture scaling moved ECE from 0.033 to 0.029 and Brier score from 0.51006 to 0.50985. The NLL difference was -0.00024 (interval -0.00100 to +0.00052). Using the deterministic temperature on MC predictions gave NLL 1.211 versus 1.209 unscaled. A repeatable likelihood gain remains unresolved.

![First-window selective risk and pooled reliability. Shading shows one seed SD for maximum softmax and joint confidence.](../results_paper/validation_v1/figures/risk_reliability.png)

### Continuous observations and diagnostic decisions

With joint MC averaging, accuracy increased from 54.38% to 63.95% over 128 to 2,048 samples. The paired gain interval was 8.65 to 10.52 pp. Below zero dB the corresponding values were 27.33% and 43.67%. At 16 windows deterministic probability and logit averaging reached 63.71% and 63.62%. Longer observation explains most of the improvement. Joint ECE rose from 0.033 to 0.149. Applying the unchanged anomaly cutoff to averaged scores reduced recall from 46.88% to 39.20%.

![Effects of extending the same recording. Reliability can worsen while classification improves.](../results_paper/validation_v1/figures/continuous.png)

We challenged the model with three trained impairments, two supervised out-of-scope signals and four unfamiliar waveform families, each with 120 recordings. With the original cutoffs, adding rules to MC gating reduced accepted challenges from 118.33 to 99.67 per checkpoint. Healthy false alarms rose from 1.09% to 4.03%. Replacing the binary cutoff with a stochastic calibration fit reduced accepted challenges to 92.67 with rules, while raising false alarms to 7.71%. The policy stayed unchanged.

The MC anomaly score achieved ROC-AUC 0.927 on trained categories and 0.844 on unfamiliar families against the same normal controls. Full first-window decisions accepted 7.22% of four-position pulses, 1.67% of differential chaos shift keying, 58.06% of four-frequency shift keying and 4.17% of multitone challenges. Deferral differs from positive detection. The classifier has no unfamiliar-family output.

### Exploratory mechanisms and cost

In 18 natural training batches across three frozen models, binary and modulation gradients opposed one another in half the bottleneck probes. Their mean norms were 0.865 and 0.823 versus 0.060 for weighted SNR. These endpoint observations support testing partial isolation but cannot reconstruct training dynamics. Matching eight training examples per class and SNR in each source gave bandwidth KS distance 0.257. The RadioML-trained representation had the largest standardized centroid separation (0.328 versus 0.222 for simulation and 0.228 for mixed training). The local RadioML archive differs in file hash from the training export.

With three CPU threads on an i5-6200U, median single-frame scoring took 2.41 ms for deterministic maximum confidence and 9.48 ms for joint MC confidence (eight warm-ups, 50 calls). MC reused one encoder traversal. Full production analysis took 11.58 ms and a local HTTP upload took 29.70 ms. These are host-specific wall times.

## VII. Limitations and next steps

New simulated draws cannot establish receiver reliability. Intervals condition on three models. Artificial prevalence, sparse family-by-SNR cells and recording-level impulses limit interpretation. Future receiver tests should separate transmitters, receivers and sessions. Policy changes require fresh confirmation data.

## VIII. Conclusion

Deterministic confidence was competitive at lower cost. Joint gating exchanged coverage for accuracy. Longer recordings improved recognition but worsened calibration. Rules reduced faulty acceptances while raising healthy alarms and leaving 4FSK exposed. We retain the current policy pending further evaluation.

## References

[1] Timothy James O'Shea, Tamoghna Roy, T. Charles Clancy. [Over-the-Air Deep Learning Based Radio Signal Classification](https://doi.org/10.1109/jstsp.2018.2797022). *IEEE Journal of Selected Topics in Signal Processing*, 2018.

[2] Zijin He, Xiaodong Zeng. [Research on Communication Signal Modulation Recognition Based on a CCLDNN](https://doi.org/10.3390/electronics13091604). *Electronics*, 2024.

[3] Shilian Zheng, Shurun Chen, Tao Chen, Zhuang Yang, Zhijin Zhao, Xiaoniu Yang. [Deep Learning-Based SNR Estimation](https://doi.org/10.1109/ojcoms.2024.3436640). *IEEE Open Journal of the Communications Society*, 2024.

[4] AnuraagChandra Singh Thakur, Masudul Imtiaz. [Binary Transformer Detectors for Automatic Modulation Detection Under Realistic Radio Frequency Impairment Conditions](https://doi.org/10.3390/signals7030052). *Signals*, 2026.

[5] Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). *ICML, PMLR 70*, 2017.

[6] Yarin Gal, Zoubin Ghahramani. [Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning](https://proceedings.mlr.press/v48/gal16.html). *ICML, PMLR 48*, 2016.

[7] AnuraagChandra Singh Thakur, Masudul Imtiaz. [Deep Learning for Automatic Modulation Classification: A Review](https://doi.org/10.3390/electronics15102163). *Electronics*, 2026.

[8] Mohamed A. Abdel‐Moneim, Walid El‐Shafai, Nariman Abdel‐Salam, El‐Sayed M. El‐Rabaie, Fathi E. Abd El‐Samie. [A survey of traditional and advanced automatic modulation classification techniques, challenges, and some novel trends](https://doi.org/10.1002/dac.4762). *International Journal of Communication Systems*, 2021.

[9] D.R. Pauluzzi, N.C. Beaulieu. [A comparison of SNR estimation techniques for the AWGN channel](https://doi.org/10.1109/26.871393). *IEEE Transactions on Communications*, 2000.

[10] Thien Huynh-The, Cam-Hao Hua, Quoc-Viet Pham, Dong-Seong Kim. [MCNet: An Efficient CNN Architecture for Robust Automatic Modulation Classification](https://doi.org/10.1109/lcomm.2020.2968030). *IEEE Communications Letters*, 2020.

[11] Taotao Li, Zhenyu Wen, Yang Long, Zhen Hong, Shilian Zheng, Li Yu, Bo Chen, Xiaoniu Yang, Ling Shao. [The Importance of Expert Knowledge for Automatic Modulation Open Set Recognition](https://doi.org/10.1109/tpami.2023.3294505). *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 2023.

[12] Sreeraj Rajendran, Wannes Meert, Vincent Lenders, Sofie Pollin. [Unsupervised Wireless Spectrum Anomaly Detection With Interpretable Features](https://doi.org/10.1109/tccn.2019.2911524). *IEEE Transactions on Cognitive Communications and Networking*, 2019.

[13] Zhiyuan Wu, Xin Xiang, Pengyu Dong, Rui Wang, Guo Xiao. [MSTFFNet: Multi-Scale Time-Frequency Fusion with Self-Estimated SNR Conditioning for Robust Automatic Modulation Recognition](https://doi.org/10.3390/s26165208). *Sensors*, 2026.

[14] Xiang Wang, Yurui Zhao, Zhitao Huang. [A Survey of Deep Transfer Learning in Automatic Modulation Classification](https://doi.org/10.1109/tccn.2025.3558027). *IEEE Transactions on Cognitive Communications and Networking*, 2025.

[15] Timothy J O'Shea, Nathan West. [Radio Machine Learning Dataset Generation with GNU Radio](https://pubs.gnuradio.org/index.php/grcon/article/view/11). *Proceedings of the 6th GNU Radio Conference*, 2016.

[16] Anu Jagannath, Jithin Jagannath. [Multi-task Learning Approach for Automatic Modulation and Wireless Signal Classification](https://arxiv.org/abs/2101.10254). *arXiv:2101.10254*, 2021.

[17] H. Xu, B. He, S. Wang. [Joint Interference Detection and Identification via Adversarial Multi-task Learning](https://arxiv.org/abs/2604.08607). *arXiv:2604.08607*, 2026.

[Evidence package](../results_paper/validation_v1/REPORT.md) | [Protocol](validation/PROTOCOL.md)
