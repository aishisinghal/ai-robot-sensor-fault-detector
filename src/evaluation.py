"""Recording-separated labelled evaluation and simple baseline."""
import numpy as np
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score)


def evaluate(predictions):
    """Report positive class = fault recording; return metrics and matrix."""
    truth = (predictions["label"].to_numpy() == "fault").astype(int)
    predicted = predictions["is_anomaly"].to_numpy().astype(int)
    return {
        "precision": precision_score(truth, predicted, zero_division=0),
        "recall": recall_score(truth, predicted, zero_division=0),
        "f1": f1_score(truth, predicted, zero_division=0),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1]),
        "truth": truth,
        "predicted": predicted,
    }


def threshold_baseline(training_features, test_features):
    """Flag windows above the training RMS 99th percentile (simple comparator)."""
    cutoff = float(np.quantile(training_features["rms"], 0.99))
    result = test_features.copy()
    result["baseline_score"] = result["rms"] / cutoff if cutoff else 0.0
    result["baseline_anomaly"] = result["rms"] > cutoff
    return result, cutoff
