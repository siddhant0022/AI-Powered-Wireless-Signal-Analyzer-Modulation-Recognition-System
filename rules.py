"""Ordered rule engine. Input scores must use the recording's calibrated units."""
import math
from dataset_loader import ANOMALY_TYPES

DIAGNOSTICS = dict(zip(ANOMALY_TYPES[1:4], ("papr_f", "clipping_ratio", "kurtosis")))


def verdict(rule, status, reason, next_step, modulation="UNKNOWN", fault="none"):
    return dict(rule=rule, status=status, reason=reason, next_step=next_step,
                effective_modulation=modulation, is_anomaly=fault != "none", anomaly_type=fault)


def decide(*, modulation="UNKNOWN", snr_db=0., confidence=0., tau=1., anomaly_type="none",
           checks=None, error=None):
    if error or not all(map(math.isfinite, (snr_db, confidence, tau))):
        return verdict(1, "Invalid", error or "Invalid signal estimates.",
                       "Recapture at least 128 finite I/Q samples with nonzero signal power.")
    d = dict(peak_bin=0, papr_f=0., kurtosis=0., clipping_ratio=0.)
    d.update(checks or {})
    flags = d.get("flags", {})
    for fault, feature in DIAGNOSTICS.items():
        if anomaly_type == fault or flags.get(feature, False):
            if fault == "jamming_tone":
                return verdict(2, "Anomaly", f"Possible narrowband interference at bin {d['peak_bin']:+d} "
                               f"(spectral PAPR {d['papr_f']:.2f}×).",
                               "Try a notch filter at the peak or switch channels.", fault=fault)
            if fault == "clipping":
                return verdict(3, "Anomaly", f"Possible ADC or amplifier clipping ({d['clipping_ratio']:.1%} near peak).",
                               "Reduce RF/IF gain or increase AGC attenuation.", fault=fault)
            return verdict(4, "Anomaly", f"Possible impulsive interference (excess kurtosis {d['kurtosis']:.2f}).",
                           "Check for switching transients. Try time-domain blanking or median filtering.", fault=fault)
    if anomaly_type in ("unknown_ofdm", "unknown_chirp"):
        return verdict(5, "Anomaly", "The model flagged a multicarrier or chirp-like waveform.",
                       "Inspect the wideband spectrum and check for OFDM or radar protocols.", fault=anomaly_type)
    if confidence < tau:
        return verdict(6, "Needs Review", f"Confidence of {confidence:.1%} is below the {tau:.1%} review threshold.",
                       "Capture more windows of the same signal or improve link margin.", modulation)
    if snr_db < 0:
        return verdict(7, "OK (Low SNR)", "Poor SNR increases the risk of high single-frame bit error rates.",
                       "Average more windows or improve received signal power.", modulation)
    if snr_db < 10:
        return verdict(8, "OK", "Fair SNR supports a conventional receiver.",
                       "Use coherent demodulation with forward error correction (FEC).", modulation)
    return verdict(9, "OK", "Good estimated SNR indicates a high-quality link.",
                   "Proceed with direct demodulation and constellation recovery.", modulation)
