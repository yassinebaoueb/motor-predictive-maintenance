"""K-Means anomaly detection (course chapter 5, unsupervised learning).

K-Means groups the training hours into k clusters using only the 4 sensor 24 h means: it never
sees the failure labels. The biggest cluster is the machines' normal behaviour; every other
cluster is an unusual operating mode, named after the sensor that moved the most
(e.g. "pressure high"). An hour is an anomaly when it falls outside the normal cluster.

The labels are used only afterwards, to check what K-Means found: which failures it catches, how
many hours ahead, and how many false alarms it raises, next to the supervised Random Forest.

Run from the repo root:
    python -m pdm.anomaly
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from pdm.data import SENSORS
from pdm.features import LABEL, NO_FAILURE

ANOMALY_FEATURES = [f"{s}_mean_24h" for s in SENSORS]
NORMAL = "normal"


@dataclass
class KMeansDetector:
    scaler: StandardScaler
    kmeans: KMeans
    features: list[str]
    normal_cluster: int
    names: list[str]

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(df[self.features])

    def cluster(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(self.kmeans.predict(self._x(df)), index=df.index, name="cluster")

    def mode(self, df: pd.DataFrame) -> pd.Series:
        """Name of the operating mode of each hour: 'normal' or e.g. 'pressure high'."""
        return self.cluster(df).map(dict(enumerate(self.names))).rename("mode")

    def is_anomaly(self, df: pd.DataFrame) -> pd.Series:
        return (self.cluster(df) != self.normal_cluster).rename("anomaly")

    def score(self, df: pd.DataFrame) -> pd.Series:
        """Distance from the normal cluster centre, in training standard deviations (0 = typical)."""
        d = np.linalg.norm(self._x(df) - self.kmeans.cluster_centers_[self.normal_cluster], axis=1)
        return pd.Series(d, index=df.index, name="anomaly_score")

    def profile(self) -> pd.DataFrame:
        """Cluster centres in sensor units, with their name and share of the training hours."""
        centres = pd.DataFrame(self.scaler.inverse_transform(self.kmeans.cluster_centers_),
                               columns=[f.removesuffix("_mean_24h") for f in self.features])
        counts = np.bincount(self.kmeans.labels_, minlength=len(self.names))
        centres.insert(0, "mode", self.names)
        centres["share"] = counts / counts.sum()
        return centres.sort_values("share", ascending=False).reset_index(drop=True)


def _cluster_names(centres_z: np.ndarray, normal: int, features: list[str]) -> list[str]:
    """Name each cluster after the sensor whose centre is furthest from the normal centre."""
    names = []
    for i, c in enumerate(centres_z):
        if i == normal:
            names.append(NORMAL)
            continue
        diff = c - centres_z[normal]
        j = int(np.argmax(np.abs(diff)))
        names.append(f"{features[j].removesuffix('_mean_24h')} {'high' if diff[j] > 0 else 'low'}")
    seen: dict[str, int] = {}
    for i, n in enumerate(names):  # keep names unique if two clusters move the same sensor
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[i] = f"{n} ({seen[n]})"
    return names


def fit_detector(train: pd.DataFrame, k: int = 5, features: list[str] | None = None,
                 seed: int = 0) -> KMeansDetector:
    """Standardise the sensor means and fit K-Means on the training hours (no labels used)."""
    features = list(features or ANOMALY_FEATURES)
    scaler = StandardScaler().fit(train[features])
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(scaler.transform(train[features]))
    normal = int(np.bincount(km.labels_).argmax())
    return KMeansDetector(scaler, km, features, normal, _cluster_names(km.cluster_centers_, normal, features))


def choose_k(train: pd.DataFrame, ks=range(2, 9), features: list[str] | None = None,
             sample: int = 20000, seed: int = 0) -> pd.DataFrame:
    """Elbow (inertia) and silhouette for each k. Silhouette is computed on a sample: it is O(n^2)."""
    features = list(features or ANOMALY_FEATURES)
    x = StandardScaler().fit_transform(train[features])
    idx = np.random.default_rng(seed).choice(len(x), size=min(sample, len(x)), replace=False)
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(x)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(x[idx], km.predict(x[idx]))})
    return pd.DataFrame(rows)


def failure_events(df: pd.DataFrame) -> pd.DataFrame:
    """One row per failure: the block of consecutive labelled hours before it.
    failure_time = one hour after the last labelled hour."""
    f = df.loc[df[LABEL] != NO_FAILURE, ["machineID", "datetime", LABEL]]
    f = f.sort_values(["machineID", "datetime"])
    if f.empty:
        return pd.DataFrame(columns=["event", "machineID", "component", "start", "failure_time"])
    new = ((f["machineID"].diff() != 0) | (f["datetime"].diff() != pd.Timedelta(hours=1))
           | (f[LABEL] != f[LABEL].shift()))
    f = f.assign(event=new.cumsum())
    ev = f.groupby("event").agg(machineID=("machineID", "first"), component=(LABEL, "first"),
                                start=("datetime", "min"), end=("datetime", "max"))
    ev["failure_time"] = ev.pop("end") + pd.Timedelta(hours=1)
    return ev.reset_index()


def warning_lead(df: pd.DataFrame, flags: pd.Series, events: pd.DataFrame) -> pd.DataFrame:
    """For each failure: was it flagged in its 24 h window, and how many hours before the failure
    did the uninterrupted run of flags that reached that window start?"""
    d = df[["machineID", "datetime"]].assign(flag=flags.values).sort_values(["machineID", "datetime"])
    run = ((d["flag"] != d["flag"].shift()) | (d["machineID"] != d["machineID"].shift())
           | (d["datetime"].diff() != pd.Timedelta(hours=1))).cumsum()
    d["run_start"] = d.groupby(run)["datetime"].transform("min")
    by_machine = dict(tuple(d.groupby("machineID")))
    out = []
    for e in events.itertuples(index=False):
        m = by_machine.get(e.machineID)
        if m is None:
            out.append({"event": e.event, "component": e.component, "caught": False, "lead_hours": np.nan})
            continue
        window = m[(m["datetime"] >= e.start) & (m["datetime"] < e.failure_time) & m["flag"]]
        caught = not window.empty
        lead = (e.failure_time - window["run_start"].min()) / pd.Timedelta(hours=1) if caught else np.nan
        out.append({"event": e.event, "component": e.component, "caught": caught, "lead_hours": lead})
    return pd.DataFrame(out)


def hours_to_next_failure(df: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """For every hour, hours until the next failure of the same machine (NaN if none follows)."""
    left = df[["machineID", "datetime"]].reset_index().sort_values("datetime")
    right = events[["machineID", "failure_time"]].sort_values("failure_time")
    m = pd.merge_asof(left, right, left_on="datetime", right_on="failure_time", by="machineID",
                      direction="forward")
    out = (m["failure_time"] - m["datetime"]) / pd.Timedelta(hours=1)
    return pd.Series(out.values, index=m["index"].values).reindex(df.index)


def compare(df: pd.DataFrame, detectors: dict[str, pd.Series], horizon_days: int = 7) -> pd.DataFrame:
    """Failures caught, warning time and false alarms for several flag series on the same hours.
    'alarms before a failure' = share of raised flags followed by a real failure of that machine
    within `horizon_days` (early warnings count, flags on a healthy machine do not)."""
    events = failure_events(df)
    normal = (df[LABEL] == NO_FAILURE).values
    soon = (hours_to_next_failure(df, events) <= 24 * horizon_days).values
    rows = []
    for name, flags in detectors.items():
        lead = warning_lead(df, flags, events)
        f = np.asarray(flags, dtype=bool)
        rows.append({
            "detector": name,
            "failures caught": f"{int(lead['caught'].sum())} / {len(lead)}",
            "caught %": lead["caught"].mean() if len(lead) else np.nan,
            "median warning (h)": lead["lead_hours"].median(),
            "false alarm rate": f[normal].mean(),
            "precision (hours)": (f & ~normal).sum() / max(f.sum(), 1),
            f"alarms before a failure (<= {horizon_days} d)": (f & soon).sum() / max(f.sum(), 1),
        })
    return pd.DataFrame(rows)


def main() -> None:
    import argparse

    from pdm.config import load_params
    from pdm.predict import load_bundle, predict
    from pdm.split import time_split

    parser = argparse.ArgumentParser(description="K-Means anomaly detection (fitted without labels).")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    params = load_params(args.params)
    df = pd.read_parquet(params["data"]["features_path"])
    train, _, test = time_split(df, **params["split"])

    print("choosing k on the training hours (elbow + silhouette):")
    for r in choose_k(train).itertuples(index=False):
        print(f"  k={r.k}: inertia {r.inertia:>12,.0f}   silhouette {r.silhouette:.3f}")

    det = fit_detector(train, k=args.k)
    print(f"\nk={args.k} clusters (centres = 24 h sensor means, fitted without labels):")
    print(det.profile().round({**{s: 1 for s in SENSORS}, "share": 3}).to_string(index=False))

    modes = det.mode(test)
    print("\nwhat each cluster turned out to be (test period, share of each true class):")
    print(pd.crosstab(modes, test[LABEL], normalize="columns").round(2).to_string())

    rf = predict(load_bundle(params["output"]["model_path"]), test) != NO_FAILURE
    table = compare(test, {"K-Means (no labels)": det.is_anomaly(test), "Random Forest (labels)": rf})
    print("\ntest period, K-Means vs Random Forest:")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
