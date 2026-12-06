"""Fit and apply the normal-only Isolation Forest model."""
from sklearn.ensemble import IsolationForest

from .feature_extraction import FEATURE_NAMES


def train_model(training_features, contamination=0.05, random_state=42):
    """Fit only on windows from healthy training recording(s)."""
    model = IsolationForest(n_estimators=200, contamination=contamination,
                            random_state=random_state, n_jobs=-1)
    model.fit(training_features[FEATURE_NAMES])
    return model


def score_features(model, features):
    """Add a comparable score; larger scores mean more unusual."""
    result = features.copy()
    result["anomaly_score"] = -model.decision_function(result[FEATURE_NAMES])
    result["prediction"] = model.predict(result[FEATURE_NAMES])
    result["is_anomaly"] = result["prediction"] == -1
    return result
