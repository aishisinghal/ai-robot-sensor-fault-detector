"""Read the small, documented CWRU MATLAB-file subset."""
from pathlib import Path
import re

import numpy as np
from scipy.io import loadmat


RECORDINGS = {
    "97": {"label": "normal", "description": "Healthy, 0 HP (training)", "load_hp": 0, "fault": "normal"},
    "98": {"label": "normal", "description": "Healthy, 1 HP (held out)", "load_hp": 1, "fault": "normal"},
    "105": {"label": "fault", "description": "Inner race, 0.007 in, 0 HP", "load_hp": 0, "fault": "inner race"},
    "118": {"label": "fault", "description": "Ball, 0.007 in, 0 HP", "load_hp": 0, "fault": "ball"},
    "130": {"label": "fault", "description": "Outer race at 6:00, 0.007 in, 0 HP", "load_hp": 0, "fault": "outer race"},
}


def find_drive_end_key(mat_data):
    """Return the DE vibration variable, ignoring MATLAB metadata keys."""
    candidates = [key for key in mat_data if re.search(r"_DE_time$", key)]
    if not candidates:
        raise ValueError("No drive-end channel ending in '_DE_time' was found in this .mat file.")
    return sorted(candidates)[0]


def load_recording(path):
    """Load one recording and validate that it contains finite numeric samples."""
    path = Path(path)
    record_id = path.stem
    if record_id not in RECORDINGS:
        raise ValueError(f"Unsupported recording {path.name}. Expected one of {', '.join(RECORDINGS)}. See data/README.md.")
    contents = loadmat(path)
    key = find_drive_end_key(contents)
    signal = np.asarray(contents[key], dtype=float).reshape(-1)
    signal = signal[np.isfinite(signal)]
    if signal.size < 2048:
        raise ValueError(f"{path.name} has only {signal.size} finite samples; at least 2048 are needed.")
    metadata = {**RECORDINGS[record_id], "recording_id": record_id, "channel": key, "path": str(path)}
    return signal, metadata


def load_dataset(data_dir):
    """Load all available supported files, with actionable missing-data errors."""
    root = Path(data_dir)
    files = [root / f"{record_id}.mat" for record_id in RECORDINGS if (root / f"{record_id}.mat").exists()]
    if not files:
        raise FileNotFoundError(f"No supported .mat files found in {root}. Follow data/README.md to download five files.")
    records = []
    for path in files:
        signal, metadata = load_recording(path)
        records.append({"signal": signal, "metadata": metadata})
    return records
