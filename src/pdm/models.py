"""Every model the project can train, built by name from params.yaml."""

from collections.abc import Callable

from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

MODELS: dict[str, Callable[..., ClassifierMixin]] = {
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "knn": lambda **p: make_pipeline(StandardScaler(), KNeighborsClassifier(**p)),
    "logistic_regression": lambda **p: make_pipeline(StandardScaler(), LogisticRegression(**p)),
}


def build_model(name: str, params: dict | None = None) -> ClassifierMixin:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose one of: {', '.join(MODELS)}")
    return MODELS[name](**(params or {}))
