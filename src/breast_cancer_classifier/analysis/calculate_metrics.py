from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

METRICS = {
    "accuracy": accuracy_score,
    "precision": lambda y_true, y_pred, y_prob: precision_score(
        y_true, y_pred, average="weighted", zero_division="0.0"
    ),
    "recall": lambda y_true, y_pred, y_prob: recall_score(
        y_true, y_pred, average="weighted", zero_division="0.0"
    ),
    "f1": lambda y_true, y_pred, y_prob: f1_score(
        y_true, y_pred, average="weighted", zero_division="0.0"
    ),
    "auc_roc": lambda y_true, y_pred, y_prob: roc_auc_score(y_true, y_prob),
}

METRIC_NAMES = list(METRICS.keys())


def calculate_metrics(y_true, y_pred, y_prob):
    return {name: metric(y_true, y_pred, y_prob) for name, metric in METRICS.items()}
