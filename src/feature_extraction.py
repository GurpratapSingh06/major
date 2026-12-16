"""
ECG Feature Extraction Module.
Extracts mathematically grounded morphological, temporal, and statistical
features from discrete ECG heartbeat segments and multi-lead waveforms.
"""

from typing import Dict, List, Optional
import numpy as np
import scipy.signal as signal
from scipy.stats import skew, kurtosis


def compute_rr_interval_features(sample_indices: np.ndarray, sampling_rate: int = 360) -> List[Dict[str, float]]:
    """
    Computes temporal RR interval features for a sequence of detected R-peaks:
    - pre_rr: Time distance to previous R-peak (seconds)
    - post_rr: Time distance to next R-peak (seconds)
    - local_rr_ratio: pre_rr / mean of neighboring RR intervals
    """
    n_peaks = len(sample_indices)
    features = []
    
    if n_peaks == 0:
        return features

    # Convert sample differences to seconds
    times = sample_indices / sampling_rate
    diffs = np.diff(times)
    median_rr = float(np.median(diffs)) if len(diffs) > 0 else 0.8

    for i in range(n_peaks):
        pre_rr = diffs[i - 1] if i > 0 else median_rr
        post_rr = diffs[i] if i < n_peaks - 1 else median_rr
        
        # Guard against zero or corrupted intervals
        pre_rr = max(0.1, min(3.0, float(pre_rr)))
        post_rr = max(0.1, min(3.0, float(post_rr)))
        
        local_avg = (pre_rr + post_rr) / 2.0
        local_ratio = pre_rr / local_avg if local_avg > 0 else 1.0
        
        features.append({
            "pre_rr": round(pre_rr, 4),
            "post_rr": round(post_rr, 4),
            "rr_diff": round(post_rr - pre_rr, 4),
            "local_rr_ratio": round(local_ratio, 4)
        })

    return features


def extract_beat_morphological_features(segment: np.ndarray) -> Dict[str, float]:
    """
    Extracts statistical and morphological features from a single segmented beat window:
    - Statistical moments: mean, std, skewness, kurtosis
    - Amplitudes: min, max, peak-to-peak amplitude
    - Signal energy, RMS (root-mean-square)
    - Zero-crossing rate
    """
    if len(segment) == 0:
        return {}

    arr = np.nan_to_num(segment, nan=0.0)
    arr_centered = arr - np.mean(arr)
    
    amp_min = float(np.min(arr))
    amp_max = float(np.max(arr))
    p2p = amp_max - amp_min
    rms = float(np.sqrt(np.mean(arr ** 2)))
    energy = float(np.sum(arr ** 2))
    
    # Zero crossing rate of centered signal
    zcr = float(np.mean(np.diff(np.sign(arr_centered)) != 0)) if len(arr_centered) > 1 else 0.0
    
    sk = float(skew(arr)) if len(arr) > 2 else 0.0
    kt = float(kurtosis(arr)) if len(arr) > 2 else 0.0

    return {
        "amp_min": round(amp_min, 4),
        "amp_max": round(amp_max, 4),
        "peak_to_peak": round(p2p, 4),
        "rms": round(rms, 4),
        "energy": round(energy, 4),
        "std_dev": round(float(np.std(arr)), 4),
        "skewness": round(sk, 4),
        "kurtosis": round(kt, 4),
        "zero_crossing_rate": round(zcr, 4)
    }


def compute_waveform_metrics(signal_array: np.ndarray, sampling_rate: int = 1000) -> Dict[str, float]:
    """
    Computes summary physiological and quality metrics for an continuous ECG lead:
    - Estimated Heart Rate (BPM) via peak detection
    - Heart rate variability (SDNN)
    - Root mean square (RMS) amplitude
    - Baseline wander / signal drift index
    """
    if len(signal_array) == 0:
        return {}

    clean_sig = np.nan_to_num(signal_array, nan=0.0)
    
    # Detect peaks with refractory period of ~300ms (min_dist in samples)
    min_distance = int(0.3 * sampling_rate)
    height_threshold = np.mean(clean_sig) + 0.5 * np.std(clean_sig)
    
    peaks, _ = signal.find_peaks(clean_sig, distance=min_distance, height=height_threshold)
    
    if len(peaks) > 1:
        peak_diffs_sec = np.diff(peaks) / sampling_rate
        bpm_inst = 60.0 / peak_diffs_sec
        # Filter physiologically plausible BPM (30 to 220)
        valid_bpms = bpm_inst[(bpm_inst >= 30) & (bpm_inst <= 220)]
        est_bpm = float(np.median(valid_bpms)) if len(valid_bpms) > 0 else 72.0
        sdnn_ms = float(np.std(peak_diffs_sec) * 1000.0)
    else:
        est_bpm = 0.0
        sdnn_ms = 0.0

    return {
        "estimated_bpm": round(est_bpm, 1),
        "sdnn_ms": round(sdnn_ms, 1),
        "detected_peaks_count": len(peaks),
        "rms_voltage": round(float(np.sqrt(np.mean(clean_sig ** 2))), 4),
        "peak_to_peak_voltage": round(float(np.ptp(clean_sig)), 4)
    }
