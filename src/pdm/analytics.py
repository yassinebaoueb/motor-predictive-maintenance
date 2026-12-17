"""Model analytics for the dashboard: confusion matrix, per-class scores, feature importance."""

import pandas as pd
from sklearn.metrics import confusion_matrix

from pdm.features import LABEL, NO_FAILURE


def class_order(classes) -> list[str]:
    """'none' first, then the components in name order."""
    rest = sorted(c for c in classes if c != NO_FAILURE)
    return [NO_FAILURE, *rest] if NO_FAILURE in classes else rest


def confusion_table(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Rows = true class, columns = predicted class, values = number of hours."""
    labels = class_order(list(bundle["model"].classes_))
    pred = bundle["model"].predict(df[bundle["features"]])
    cm = confusion_matrix(df[LABEL], pred, labels=labels)
    return pd.DataFrame(cm, index=pd.Index(labels, name="true"), columns=pd.Index(labels, name="predicted"))


def per_class_scores(metrics_split: dict) -> pd.DataFrame:
    """Precision, recall, F1 and support per class from one split of metrics.json."""
    report = metrics_split["per_class"]
    classes = class_order([k for k, v in report.items() if isinstance(v, dict) and "support" in v
                           and k not in ("macro avg", "weighted avg")])
    rows = [{"class": c, "precision": report[c]["precision"], "recall": report[c]["recall"],
             "f1": report[c]["f1-score"], "support": int(report[c]["support"])} for c in classes]
    return pd.DataFrame(rows)


def feature_importance(bundle: dict, top: int = 15) -> pd.DataFrame:
    """Impurity-based importance of each feature (tree models), largest first."""
    model = bundle["model"]
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])
    imp = pd.DataFrame({"feature": bundle["features"], "importance": model.feature_importances_})
    return imp.sort_values("importance", ascending=False).head(top).reset_index(drop=True)
