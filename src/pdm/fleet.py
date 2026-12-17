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


# ---------- live replay: stream the real hourly data of one machine ----------

def machine_risk_peak(bundle: dict, df: pd.DataFrame, machine_id: int) -> pd.Timestamp:
    """Hour of the highest failure probability of one machine (first one if several)."""
    rows = df[df["machineID"] == machine_id]
    return rows.loc[failure_probability(bundle, rows).idxmax(), "datetime"]


def replay_start(bundle: dict, df: pd.DataFrame, machine_id: int, hours_before: int = 72) -> pd.Timestamp:
    """Where a replay begins: `hours_before` hours before the machine's riskiest hour, so the viewer
    watches the failure build up. The peak is searched after the first `2 * hours_before` hours,
    so the charts already have history when the replay starts."""
    rows = df[df["machineID"] == machine_id]
    first = rows["datetime"].min()
    later = rows[rows["datetime"] >= first + pd.Timedelta(hours=2 * hours_before)]
    peak = machine_risk_peak(bundle, later if not later.empty else rows, machine_id)
    return max(first, peak - pd.Timedelta(hours=hours_before))


def assess_machine(bundle: dict, df: pd.DataFrame, machine_id: int, at,
                   fuzzy: FuzzyHealth | None = None) -> dict | None:
    """Full assessment (classifier, fuzzy, expert) of one machine's latest reading at or before `at`."""
    snap = fleet_snapshot(bundle, df[df["machineID"] == machine_id], at, fuzzy)
    return None if snap.empty else snap.iloc[0].to_dict()


SEVERITY = {"healthy": 0, "warning": 1, "critical": 2}


def detect_alerts(prev: dict | None, curr: dict) -> list[dict]:
    """Events worth logging when a machine moves from reading `prev` to reading `curr`:
    health level change, new failure prediction, new actions, and (if the readings carry an
    'anomaly_mode') K-Means leaving or re-entering the normal cluster. Each event has a severity level."""
    events = []
    level = curr["level"]
    mode = curr.get("anomaly_mode")
    if prev is None:
        if level != "healthy":
            text = f"monitoring started: health {level} ({curr['health']:.0f} %)"
            events.append({"level": level, "text": text})
        if mode not in (None, "normal"):
            events.append({"level": "warning", "text": f"K-Means: unusual pattern, {mode}"})
        return events
    if mode is not None and mode != prev.get("anomaly_mode"):
        if mode == "normal":
            events.append({"level": "healthy", "text": "K-Means: back in the normal cluster"})
        else:
            score = curr.get("anomaly_score", float("nan"))
            text = f"K-Means: unusual pattern, {mode} (score {score:.1f})"
            events.append({"level": "warning", "text": text})
    if level != prev["level"]:
        worse = SEVERITY[level] > SEVERITY[prev["level"]]
        verb = "dropped" if worse else "recovered"
        events.append({"level": level, "text": f"health {verb} to {level} ({curr['health']:.0f} %)"})
    if curr["prediction"] != prev["prediction"] and curr["prediction"] != "none":
        events.append({"level": "critical" if level == "critical" else "warning",
                       "text": f"model predicts {curr['prediction']} failure within 24 h "
                               f"(p = {curr['failure_prob']:.0%}, expert check: {curr['status']})"})
    for action in sorted(set(curr["actions"]) - set(prev["actions"])):
        events.append({"level": level, "text": f"action: {action}"})
    return events
