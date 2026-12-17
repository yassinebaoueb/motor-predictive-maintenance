"""PCA of the feature table (course chapter 5, dimensionality reduction).

PCA finds new axes (principal components) that are combinations of the 39 features, ordered by how
much of the spread (variance) of the data they keep. It answers two questions for the report:
- how many independent directions the data really has (explained variance, scree plot);
- whether the hours before a failure sit apart from normal hours (2-D projection).

The scaler and the PCA are fitted on the training period only, like the model, so nothing from
the validation or test hours leaks into the axes.

Run from the repo root:
    python -m pdm.analysis
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from pdm.features import LABEL, NO_FAILURE


@dataclass
class PCAResult:
    scaler: StandardScaler
    pca: PCA
    features: list[str]

    @property
    def explained(self) -> pd.DataFrame:
        """Variance kept by each component, alone and cumulated."""
        ratio = self.pca.explained_variance_ratio_
        return pd.DataFrame({
            "component": [f"PC{i + 1}" for i in range(len(ratio))],
            "variance": ratio,
            "cumulative": np.cumsum(ratio),
        })

    def n_for(self, share: float) -> int:
        """Smallest number of components that keeps at least `share` of the variance."""
        return int(np.searchsorted(np.cumsum(self.pca.explained_variance_ratio_), share) + 1)

    def loadings(self, n_components: int = 3) -> pd.DataFrame:
        """Weight of each feature in each of the first components (rows = features)."""
        cols = [f"PC{i + 1}" for i in range(n_components)]
        return pd.DataFrame(self.pca.components_[:n_components].T, index=self.features, columns=cols)

    def top_features(self, component: int, k: int = 5) -> pd.DataFrame:
        """The k features with the largest absolute weight in one component (1-based)."""
        w = self.loadings(component)[f"PC{component}"]
        top = w.abs().sort_values(ascending=False).head(k).index
        return pd.DataFrame({"feature": top, "weight": w[top].round(3).values})

    def transform(self, df: pd.DataFrame, n_components: int = 2) -> pd.DataFrame:
        z = self.pca.transform(self.scaler.transform(df[self.features]))[:, :n_components]
        return pd.DataFrame(z, columns=[f"PC{i + 1}" for i in range(n_components)], index=df.index)


def fit_pca(train: pd.DataFrame, features: list[str]) -> PCAResult:
    """Standardise (mean 0, std 1) then fit a PCA with all components on the training rows."""
    scaler = StandardScaler().fit(train[features])
    pca = PCA(random_state=0).fit(scaler.transform(train[features]))
    return PCAResult(scaler, pca, list(features))


def projection_sample(result: PCAResult, df: pd.DataFrame, n_none: int = 3000, seed: int = 0,
                      n_components: int = 2) -> pd.DataFrame:
    """PCA coordinates of every failure-window hour plus a random sample of normal hours, with labels.
    Sampling keeps the plot readable: there are ~50 normal hours for each failure hour."""
    fail = df[df[LABEL] != NO_FAILURE]
    none = df[df[LABEL] == NO_FAILURE]
    sample = pd.concat([none.sample(n=min(n_none, len(none)), random_state=seed), fail])
    out = result.transform(sample, n_components)
    out[LABEL] = sample[LABEL].values
    return out.reset_index(drop=True)


def class_separation(points: pd.DataFrame, axes: tuple[str, str] = ("PC1", "PC2")) -> pd.DataFrame:
    """Distance of each class centre from the normal-hours centre in a plane of two components,
    in units of the normal hours' spread. Above ~1 the class is visibly apart from normal hours."""
    axes = list(axes)
    normal = points[points[LABEL] == NO_FAILURE][axes]
    centre, spread = normal.mean(), float(np.sqrt(normal.var().sum()))
    rows = []
    for label, group in points.groupby(LABEL):
        if label == NO_FAILURE:
            continue
        d = float(np.linalg.norm(group[axes].mean() - centre)) / spread
        rows.append({"class": label, "hours": len(group), "distance": round(d, 2)})
    return pd.DataFrame(rows)


def main() -> None:
    import argparse

    from pdm.config import load_params
    from pdm.features import feature_columns
    from pdm.split import time_split

    parser = argparse.ArgumentParser(description="PCA of the feature table (fitted on the training period).")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    params = load_params(args.params)
    df = pd.read_parquet(params["data"]["features_path"])
    features = feature_columns(df)
    train, _, test = time_split(df, **params["split"])
    result = fit_pca(train, features)

    ev = result.explained
    print(f"{len(features)} features, PCA fitted on {len(train):,} training hours\n")
    print("variance kept by the first components:")
    for _, r in ev.head(8).iterrows():
        print(f"  {r.component:>4}: {r.variance:6.1%}   cumulative {r.cumulative:6.1%}")
    for share in (0.8, 0.9, 0.95):
        print(f"components needed for {share:.0%} of the variance: {result.n_for(share)}")
    for c in range(1, 6):
        top = ", ".join(f"{f} ({w:+.2f})" for f, w in result.top_features(c).itertuples(index=False))
        print(f"\nPC{c} mainly = {top}")

    points = projection_sample(result, test, n_components=5)
    for axes in (("PC1", "PC2"), ("PC3", "PC4")):
        print(f"\nseparation from normal hours in the {axes[0]}-{axes[1]} plane "
              "(test period, 1 = one normal spread):")
        for r in class_separation(points, axes).itertuples(index=False):
            print(f"  {r[0]}: {r[2]:.2f}  ({r[1]} hours)")


if __name__ == "__main__":
    main()
