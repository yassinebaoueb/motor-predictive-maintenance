"""Scores used everywhere in the project (main metric: macro F1)."""

from sklearn.metrics import classification_report, f1_score, precision_score, recall_score


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    return {
        "macro_f1": round(f1_score(y, pred, average="macro"), 4),
        "macro_precision": round(precision_score(y, pred, average="macro", zero_division=0), 4),
        "macro_recall": round(recall_score(y, pred, average="macro", zero_division=0), 4),
        "per_class": classification_report(y, pred, output_dict=True, zero_division=0),
    }
