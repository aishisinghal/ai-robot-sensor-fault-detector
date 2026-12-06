"""Time and frequency features for short, non-overlapping signal windows."""
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


FEATURE_NAMES = ["mean", "std", "rms", "minimum", "maximum", "peak_to_peak", "energy", "skewness", "kurtosis", "dominant_frequency_hz", "spectral_centroid_hz"]


def extract_features(window, sample_rate=12000):
    """Summarize a finite vibration window without changing its amplitude."""
    x = np.asarray(window, dtype=float).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size < 8:
        raise ValueError("A feature window must contain at least 8 finite samples.")
    centered = x - np.mean(x)
    magnitude = np.abs(np.fft.rfft(centered))
    frequencies = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
    if magnitude.size:
        magnitude[0] = 0
    total = magnitude.sum()
    centroid = float(np.sum(frequencies * magnitude) / total) if total > 0 else 0.0
    skewness = float(skew(x, bias=False)) if x.size > 2 else 0.0
    excess_kurtosis = float(kurtosis(x, fisher=True, bias=False)) if x.size > 3 else 0.0
    # Constant or near-constant windows make these shape statistics undefined.
    if not np.isfinite(skewness):
        skewness = 0.0
    if not np.isfinite(excess_kurtosis):
        excess_kurtosis = 0.0
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "rms": float(np.sqrt(np.mean(x ** 2))),
        "minimum": float(np.min(x)),
        "maximum": float(np.max(x)),
        "peak_to_peak": float(np.ptp(x)),
        "energy": float(np.sum(x ** 2)),
        "skewness": skewness,
        "kurtosis": excess_kurtosis,
        "dominant_frequency_hz": float(frequencies[1 + np.argmax(magnitude[1:])]) if magnitude.size > 1 else 0.0,
        "spectral_centroid_hz": centroid,
    }


def make_windows(signal, window_size=2048):
    """Split one recording into non-overlapping windows; discard a short tail."""
    x = np.asarray(signal, dtype=float).reshape(-1)
    count = len(x) // window_size
    if count < 1:
        raise ValueError(f"Recording is shorter than the {window_size}-sample window size.")
    return [x[i * window_size:(i + 1) * window_size] for i in range(count)]


def recording_features(signal, metadata, window_size=2048):
    rows = []
    for number, window in enumerate(make_windows(signal, window_size)):
        rows.append({**extract_features(window), **metadata, "window": number,
                     "start_seconds": number * window_size / 12000,
                     "end_seconds": (number + 1) * window_size / 12000})
    return pd.DataFrame(rows)
