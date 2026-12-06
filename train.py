"""Train on recording 97 and evaluate on separate recordings."""
from pathlib import Path
import json

import joblib
import pandas as pd

from src.data_loader import load_dataset
from src.feature_extraction import recording_features
from src.anomaly_detection import train_model, score_features
from src.evaluation import evaluate, threshold_baseline


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "cwru"
MODEL_DIR = ROOT / "models"


def main():
    records = load_dataset(DATA_DIR)
    frames = [recording_features(item["signal"], item["metadata"]) for item in records]
    all_features = pd.concat(frames, ignore_index=True)
    training = all_features[all_features["recording_id"] == "97"]
    testing = all_features[all_features["recording_id"] != "97"]
    if training.empty:
        raise ValueError("Training recording 97.mat is required. See data/README.md.")
    if testing.empty:
        raise ValueError("Add held-out files 98.mat, 105.mat, 118.mat, and 130.mat for evaluation.")
    model = train_model(training)
    scored = score_features(model, testing)
    metrics = evaluate(scored)
    baseline_scored, baseline_cutoff = threshold_baseline(training, testing)
    baseline_metrics = evaluate(baseline_scored.rename(columns={"baseline_anomaly": "is_anomaly"}))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "isolation_forest.joblib")
    scored.to_csv(MODEL_DIR / "evaluation_windows.csv", index=False)
    summary = {key: float(metrics[key]) for key in ("precision", "recall", "f1")}
    summary["rms_threshold_baseline"] = {
        "training_rms_99th_percentile": baseline_cutoff,
        "precision": float(baseline_metrics["precision"]),
        "recall": float(baseline_metrics["recall"]),
        "f1": float(baseline_metrics["f1"]),
    }
    summary["recordings"] = sorted(all_features["recording_id"].unique().tolist())
    summary["training_recordings"] = ["97"]
    summary["evaluation_recordings"] = sorted(testing["recording_id"].unique().tolist())
    summary["confusion_matrix_labels"] = ["normal", "fault"]
    summary["confusion_matrix"] = metrics["confusion_matrix"].tolist()
    (MODEL_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Model trained on recording(s): 97")
    print("Held-out evaluation recordings:", ", ".join(summary["evaluation_recordings"]))
    print(f"Precision {summary['precision']:.3f} | Recall {summary['recall']:.3f} | F1 {summary['f1']:.3f}")
    baseline = summary["rms_threshold_baseline"]
    print(f"RMS 99th-percentile baseline — Precision {baseline['precision']:.3f} | Recall {baseline['recall']:.3f} | F1 {baseline['f1']:.3f}")
    print("Saved model and results under models/.")


if __name__ == "__main__":
    main()
