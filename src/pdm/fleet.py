"""Views of the whole fleet and of one machine over time, used by the dashboard.

Only selection and reshaping live here: predictions, fuzzy health and the expert diagnosis
all come from pdm.monitor, so the dashboard shows exactly what `python -m pdm.monitor` prints.
"""

import pandas as pd

from pdm.data import SENSORS
from pdm.features import LABEL
from pdm.health import FuzzyHealth
from pdm.monitor import add_z_scores, assess, failure_probability


def fleet_snapshot(bundle: dict, df: pd.DataFrame, at, fuzzy: FuzzyHealth | None = None) -> pd.DataFrame:
    """Latest reading of every machine at or before time `at`, assessed, riskiest first.

    Adds the true label of that hour (`actual`: the component that really failed within 24 h, or none)
    so predictions can be checked against what happened.
    """
    past = df[df["datetime"] <= pd.Timestamp(at)]
    latest = past.sort_values("datetime").groupby("machineID").tail(1)
    if latest.empty:
        return pd.DataFrame()
    report = assess(bundle, latest, fuzzy)
    report["actual"] = latest[LABEL]
    return report.sort_values(["failure_prob", "health"], ascending=[False, True]).reset_index(drop=True)


def machine_history(bundle: dict, df: pd.DataFrame, machine_id: int, end, hours: int = 168) -> pd.DataFrame:
    """The last `hours` readings of one machine up to `end`: 24 h sensor means, z-scores,
    failure probability, prediction and true label. Fast: no fuzzy or expert step."""
    end = pd.Timestamp(end)
    start = end - pd.Timedelta(hours=hours)
    rows = df[(df["machineID"] == machine_id) & (df["datetime"] > start) & (df["datetime"] <= end)]
    rows = rows.sort_values("datetime")
    out = add_z_scores(rows, bundle["baseline"])
    keep = ["datetime", *(f"{s}_mean_24h" for s in SENSORS), *(f"{s}_z" for s in SENSORS), LABEL]
    out = out[keep].rename(columns={LABEL: "actual"})
    if rows.empty:
        return out.assign(failure_prob=pd.Series(dtype=float), prediction=pd.Series(dtype=str))
    out["failure_prob"] = failure_probability(bundle, rows).round(3)
    out["prediction"] = bundle["model"].predict(rows[bundle["features"]])
    return out.reset_index(drop=True)


def level_counts(report: pd.DataFrame) -> dict[str, int]:
    """Number of machines in each health level, always with the three keys."""
    counts = report["level"].value_counts()
    return {level: int(counts.get(level, 0)) for level in ("critical", "warning", "healthy")}


def failures_between(failures: pd.DataFrame | None, machine_id: int, start, end) -> pd.DataFrame:
    """Real failure events (PdM_failures.csv) of one machine in a time window: the ground truth."""
    if failures is None or failures.empty:
        return pd.DataFrame(columns=["datetime", "failure"])
    f = failures[(failures["machineID"] == machine_id)
                 & (failures["datetime"] > pd.Timestamp(start)) & (failures["datetime"] <= pd.Timestamp(end))]
    return f[["datetime", "failure"]].reset_index(drop=True)
