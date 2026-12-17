"""PCA of the feature table."""

import numpy as np
import pandas as pd
import pytest

from pdm.analysis import class_separation, fit_pca, projection_sample
from pdm.features import LABEL, feature_columns
from pdm.split import time_split


@pytest.fixture(scope="module")
def pca_setup(trained_project):
    _, params = trained_project
    df = pd.read_parquet(params["data"]["features_path"])
    train, _, test = time_split(df, **params["split"])
    return fit_pca(train, feature_columns(df)), train, test


def test_explained_variance_is_a_full_ordered_split(pca_setup):
    result, _, _ = pca_setup
    ev = result.explained
    assert ev["variance"].is_monotonic_decreasing
    assert ev["cumulative"].iloc[-1] == pytest.approx(1.0)
    assert 1 <= result.n_for(0.8) <= result.n_for(0.95) <= len(result.features)


def test_components_are_unit_vectors(pca_setup):
    result, _, _ = pca_setup
    loadings = result.loadings(3)
    assert np.allclose((loadings ** 2).sum(), 1.0)
    assert len(result.top_features(1, 4)) == 4


def test_training_scores_are_centred(pca_setup):
    result, train, _ = pca_setup
    z = result.transform(train, 2)
    assert np.allclose(z.mean(), 0, atol=1e-6)


def test_projection_keeps_every_failure_hour(pca_setup):
    result, _, test = pca_setup
    points = projection_sample(result, test, n_none=100, n_components=3)
    assert list(points.columns) == ["PC1", "PC2", "PC3", LABEL]
    assert (points[LABEL] != "none").sum() == (test[LABEL] != "none").sum()
    assert (points[LABEL] == "none").sum() == 100


def test_separation_is_zero_for_identical_groups():
    points = pd.DataFrame({"PC1": [0.0, 1.0, 0.0, 1.0], "PC2": [0.0, 1.0, 0.0, 1.0],
                           LABEL: ["none", "none", "comp1", "comp1"]})
    sep = class_separation(points)
    assert sep.loc[0, "class"] == "comp1"
    assert sep.loc[0, "distance"] == 0
