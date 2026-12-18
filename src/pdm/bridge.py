"""Bridge between the two levels: the fan (edge, every second) feeds the fleet failure prediction (hours).

The fleet Random Forest (pdm.train) cannot read the fan: it needs pressure, the error log, maintenance
dates and the machine model of an Azure machine. What does carry over between machines is the pattern
the EDA found: before a failure, ONE sensor drifts away from that machine's own normal and error codes
appear. So the bridge model is trained on the 100 Azure machines with machine-independent features only:

- for each sensor, the 3 h and 24 h means as a z-score against the machine's own normal (median and
  robust spread of its hourly readings in the training period; for the fan, its first 48 h),
- the errors of the last 24 h, grouped by the sensor their component is tied to (EDA level 5:
  error1 -> volt/comp1, error2+3 -> rotate/comp2, error4 -> pressure/comp3, error5 -> vibration/comp4).

The fan is turned into the same hourly rows: rotation = measured rpm (from the current ripple),
vibration = mean RMS, volt and pressure not fitted (z = 0, "nothing unusual"), and the ESP32's alarms
become error codes (friction / overload -> rotation group, imbalance / misalignment / looseness ->
vibration group). The model then predicts, every hour, the failure within the next 24 h, and
`evaluate_fans` checks it on simulated fan lives where the failure time is known in advance.

    python -m pdm.bridge                       # train on Azure, then test on simulated fan lives
    python -m pdm.bridge log --port COM5       # log the real fan's hours (the dashboard does it too)
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from pdm.data import SENSORS
from pdm.evaluate import evaluate
from pdm.features import LABEL, NO_FAILURE
from pdm.rig import RIG_FEATURES, simulate_window, window_features
from pdm.rig_monitor import load_rig_tree
from pdm.split import time_split, undersample

WINDOWS = (3, 24)
SENSOR_ERRORS = {"volt": ["error1"], "rotate": ["error2", "error3"], "pressure": ["error4"],
                 "vibration": ["error5"]}
BRIDGE_FEATURES = [f"{s}_z_{w}h" for s in SENSORS for w in WINDOWS] + [f"{s}_errors_24h" for s in SENSORS]
FAN_ID = 101
FAN_SENSORS = ["rotate", "vibration"]  # what the fan rig measures; volt and pressure are not fitted
FAULT_SENSOR = {"imbalance": "vibration", "misalignment": "vibration", "looseness": "vibration",
                "friction": "rotate", "overload": "rotate"}
FAN_PART = {"comp2": "rotation side: bearing / load", "comp4": "vibration side: rotor / mount",
            "comp1": "supply side", "comp3": "pressure side"}
COMMISSIONING_H = 48  # the fan's normal is learnt during its first 48 h


# ---------- features shared by the Azure machines and the fan ----------

def baseline(hourly: pd.DataFrame, until: pd.Timestamp | None = None) -> pd.DataFrame:
    """Each machine's own normal: median and robust spread (1.4826 x MAD) of its hourly readings."""
    h = hourly if until is None else hourly[hourly["datetime"] < until]
    g = h.groupby("machineID")[SENSORS]
    med = g.median()
    mad = g.apply(lambda d: (d - d.median()).abs().median()) * 1.4826
    return pd.concat({"median": med, "scale": mad.clip(lower=1e-9)}, axis=1)


def bridge_features(hourly: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Hourly rows (machineID, datetime, SENSORS, error1..5 events that hour) -> BRIDGE_FEATURES.
    A sensor that is not fitted (NaN) gets z = 0. An optional `segment` column restarts the rolling
    history (the fan: a new segment after each repair, so the old fault does not linger for 24 h)."""
    df = hourly.sort_values(["machineID", "datetime"]).reset_index(drop=True)
    out = df[["machineID", "datetime"]].copy()
    keys = [df["machineID"], df["segment"]] if "segment" in df else [df["machineID"]]
    med = base["median"].reindex(df["machineID"]).reset_index(drop=True)
    scale = base["scale"].reindex(df["machineID"]).reset_index(drop=True)
    for s in SENSORS:
        for w in WINDOWS:
            mean = df[s].groupby(keys).transform(lambda x, w=w: x.rolling(w, min_periods=w).mean())
            out[f"{s}_z_{w}h"] = ((mean - med[s]) / scale[s]).fillna(0.0)
        errors = df[SENSOR_ERRORS[s]].sum(axis=1)
        out[f"{s}_errors_24h"] = errors.groupby(keys).transform(
            lambda x: x.rolling(24, min_periods=1).sum())
    return out


# ---------- the bridge model, trained on the 100 Azure machines ----------

def azure_sets(features_path: str, split: dict, n_none: int, seed: int = 42) -> dict:
    df = pd.read_parquet(features_path)
    base = baseline(df, pd.Timestamp(split["val_start"]))  # normal learnt on the training period only
    feats = bridge_features(df, base)  # sorted by machine and time
    feats[LABEL] = df.sort_values(["machineID", "datetime"])[LABEL].to_numpy()
    train, val, test = time_split(feats, split["val_start"], split["test_start"], split["gap_hours"])
    return {"train": undersample(train, n_none, seed), "val": val, "test": test}


def train_bridge(sets: dict, depths=(8, 12, 16)) -> tuple[RandomForestClassifier, dict]:
    """Random Forest on BRIDGE_FEATURES, depth chosen on validation (macro F1)."""
    best, scores = None, {}
    for d in depths:
        rf = RandomForestClassifier(n_estimators=100, max_depth=d, random_state=0, n_jobs=-1)
        rf.fit(sets["train"][BRIDGE_FEATURES], sets["train"][LABEL])
        scores[d] = evaluate(rf, sets["val"][BRIDGE_FEATURES], sets["val"][LABEL])["macro_f1"]
        if best is None or scores[d] > scores[best[0]]:
            best = (d, rf)
    model = best[1]
    test = evaluate(model, sets["test"][BRIDGE_FEATURES], sets["test"][LABEL])
    return model, {"val_macro_f1_by_depth": scores, "max_depth": best[0], "test": test}


def failure_probability(model, feats: pd.DataFrame) -> pd.DataFrame:
    """P(failure within 24 h) = 1 - P(none), and the most likely component."""
    proba = pd.DataFrame(model.predict_proba(feats[BRIDGE_FEATURES]), columns=model.classes_,
                         index=feats.index)
    comps = proba.drop(columns=NO_FAILURE)
    return pd.DataFrame({"failure_prob": 1 - proba[NO_FAILURE], "component": comps.idxmax(axis=1)})


# ---------- the fan: edge windows -> hourly rows ----------

def fan_hour(features: list[dict], predictions: list[str]) -> dict:
    """One hour of fan windows -> one Azure-like reading (rotate, vibration; volt, pressure not fitted)
    plus the share of windows the ESP32 diagnosed as each fault group."""
    f = pd.DataFrame(features)
    share = {s: np.mean([FAULT_SENSOR.get(p) == s for p in predictions]) for s in FAN_SENSORS}
    return {"rotate": float(f["speed_rpm"].mean()), "vibration": float(f["vib_rms"].mean()),
            "volt": np.nan, "pressure": np.nan, **{f"alarm_{s}": share[s] for s in FAN_SENSORS}}


def alarms_to_errors(hours: pd.DataFrame, min_share: float = 0.5, quiet_h: int = 12) -> pd.DataFrame:
    """ESP32 alarms -> error codes like the Azure log: an error when most windows of the hour show the
    fault group, at most one per group every `quiet_h` hours (a log records events, not every second)."""
    out = hours.copy()
    for e in ("error1", "error2", "error3", "error4", "error5"):
        out[e] = 0
    for s, code in (("rotate", "error2"), ("vibration", "error5")):
        last = -10 ** 9
        for i, share in enumerate(out[f"alarm_{s}"].to_numpy()):
            if share >= min_share and i - last >= quiet_h:
                out.loc[out.index[i], code] = 1
                last = i
    return out


def simulate_fan_life(tree, days: int, failures: list[tuple[int, str]], seed: int = 0,
                      windows_per_hour: int = 6, ramp_h: int = 48, start: str = "2026-01-01",
                      nuisances: list[tuple[int, int, str, float]] = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hourly rows of one fan running `days` days. Each failure (hour, fault) is preceded by `ramp_h`
    hours where the fault grows from mild to severe (like the 1-2 day drift seen in the Azure data);
    at the failure hour the part is replaced and the fan is normal again. The edge tree diagnoses every
    window (monitoring only: the speed command is not applied here). `nuisances` (start hour, end hour,
    fault, severity) are mild faults that come and go WITHOUT a failure (dust on a blade, a loose screw
    tightened later): what a real fan also does, and the source of false alarms."""
    rng = np.random.default_rng(seed)
    rpm, current = rng.uniform(1300, 1700), rng.uniform(1.0, 1.4)  # this fan's own healthy values
    state, severity = ["normal"] * (days * 24), np.zeros(days * 24)
    for a, b, fault, sev in nuisances:
        state[a:b], severity[a:b] = [fault] * (b - a), sev
    for hour, fault in failures:
        for h in range(max(0, hour - ramp_h), hour):
            state[h], severity[h] = fault, 0.15 + 0.85 * (h - (hour - ramp_h)) / ramp_h
    rows, feats = [], []
    for h in range(days * 24):
        windows = [simulate_window(state[h], rng, severity=max(severity[h], 0.01), speed_factor=1.0,
                                   rpm=rpm * rng.normal(1, 0.003), current=current)
                   for _ in range(windows_per_hour)]
        feats.append([window_features(w["vib"], w["cur"]) for w in windows])
    preds = tree.predict(pd.DataFrame([f for fs in feats for f in fs])[RIG_FEATURES])
    for h, fs in enumerate(feats):
        p = list(preds[h * windows_per_hour:(h + 1) * windows_per_hour])
        rows.append({"machineID": FAN_ID, "datetime": pd.Timestamp(start) + pd.Timedelta(hours=h),
                     "segment": sum(h >= fh for fh, _ in failures),  # +1 after each repair
                     "true_state": state[h], **fan_hour(fs, p)})
    hours = alarms_to_errors(pd.DataFrame(rows))
    fails = pd.DataFrame([{"machineID": FAN_ID, "datetime": pd.Timestamp(start) + pd.Timedelta(hours=h),
                           "fault": f, "component": "comp4" if FAULT_SENSOR[f] == "vibration" else "comp2"}
                          for h, f in failures])
    return hours, fails


def predict_fan(model, hours: pd.DataFrame) -> pd.DataFrame:
    """Fan hourly rows -> bridge features (normal = first 48 h) -> failure probability per hour."""
    base = baseline(hours.iloc[:COMMISSIONING_H])
    feats = bridge_features(hours, base)
    out = pd.concat([hours.sort_values("datetime").reset_index(drop=True),
                     feats[BRIDGE_FEATURES], failure_probability(model, feats)], axis=1)
    out.loc[: COMMISSIONING_H - 1, ["failure_prob"]] = 0.0  # still learning what is normal
    return out


class FanHourLog:
    """Turns the live ESP32 windows into one hourly row per clock hour, appended to a CSV that the
    dashboard and `predict_fan` read. Stopped windows count as alarms of the fault that stopped it."""

    def __init__(self, path: str | Path = "data/rig/fan_hours.csv"):
        self.path = Path(path)
        self.hour: pd.Timestamp | None = None
        self.features: list[dict] = []
        self.predictions: list[str] = []
        self.last_fault = "normal"

    def add(self, window: dict, now: pd.Timestamp | None = None) -> dict | None:
        """Add one window; returns the finished hourly row when the clock hour changed."""
        hour = (now or pd.Timestamp.now()).floor("h")
        row = self.flush() if self.hour is not None and hour != self.hour else None
        self.hour = hour
        if window["stopped"]:
            self.predictions.append(self.last_fault)
        else:
            self.features.append(window["features"])
            self.predictions.append(window["prediction"])
            self.last_fault = window["prediction"]
        return row

    def flush(self) -> dict | None:
        if not self.features:
            self.predictions = []
            return None
        row = {"machineID": FAN_ID, "datetime": self.hour, "windows": len(self.predictions),
               **fan_hour(self.features, self.predictions)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(self.path, mode="a", header=not self.path.exists(), index=False)
        self.features, self.predictions = [], []
        return row


def load_fan_hours(path: str | Path = "data/rig/fan_hours.csv") -> pd.DataFrame | None:
    """The logged hours as hourly rows with error codes, or None when nothing was logged yet."""
    path = Path(path)
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["datetime"]).groupby("datetime", as_index=False).last()
    return alarms_to_errors(df.sort_values("datetime").reset_index(drop=True))


# ---------- test on the future: does it warn before the fan fails? ----------

def evaluate_fans(pred: pd.DataFrame, fails: pd.DataFrame, threshold: float = 0.5,
                  horizon_h: int = 24, early_h: int = 72) -> dict:
    """Per failure: caught = an alarm in the 24 h before it; lead = hours between the first alarm of
    the `early_h` hours before it and the failure; right part = predicted component matches.
    False alarms: alarm hours not within `early_h` hours before a failure."""
    alarm = pred["failure_prob"] >= threshold
    near = pd.Series(False, index=pred.index)
    events = []
    for _, f in fails.iterrows():
        same = pred["machineID"] == f["machineID"]
        dt = (f["datetime"] - pred["datetime"]).dt.total_seconds() / 3600
        window = same & (dt > 0) & (dt <= horizon_h)
        early = same & (dt > 0) & (dt <= early_h)
        near |= early
        first = pred.loc[early & alarm, "datetime"].min()
        comp = pred.loc[window & alarm, "component"].mode()
        events.append({"fault": f["fault"], "caught": bool((window & alarm).any()),
                       "lead_h": float((f["datetime"] - first).total_seconds() / 3600) if pd.notna(first)
                       else 0.0,
                       "right_part": bool(len(comp) and comp.iloc[0] == f["component"])})
    ev = pd.DataFrame(events)
    normal = ~near
    return {"failures": len(ev), "caught": int(ev["caught"].sum()),
            "median_lead_h": float(ev.loc[ev["caught"], "lead_h"].median()) if ev["caught"].any() else 0.0,
            "right_part": int(ev["right_part"].sum()),
            "false_alarm_rate": float(alarm[normal].mean()) if normal.any() else 0.0,
            "by_fault": ev.groupby("fault")["caught"].agg(["sum", "count"]).to_dict(orient="index")}


def fan_scenarios(n_fans: int = 6, days: int = 30, seed: int = 0) -> list[tuple[int, list, list]]:
    """Fan lives with 2 failures each (random hours after commissioning, random faults) and one mild
    fault of 1-3 days that never leads to a failure."""
    rng = np.random.default_rng(seed)
    faults = list(FAULT_SENSOR)
    out = []
    for i in range(n_fans):
        h1 = int(rng.integers(5 * 24, 13 * 24))
        h2 = int(rng.integers(h1 + 9 * 24, days * 24 - 24))
        n0 = int(rng.integers(h1 + 2 * 24, h2 - 6 * 24))  # between the failures, away from both
        nuisance = (n0, n0 + int(rng.integers(24, 72)), faults[rng.integers(len(faults))],
                    float(rng.uniform(0.2, 0.4)))
        out.append((i, [(h1, faults[rng.integers(len(faults))]), (h2, faults[rng.integers(len(faults))])],
                    [nuisance]))
    return out


def run(params: dict, n_fans: int = 6, days: int = 30) -> dict:
    cfg = params.get("bridge", {})
    sets = azure_sets(params["data"]["features_path"], params["split"], params["undersample"]["n_none"])
    model, metrics = train_bridge(sets, tuple(cfg.get("depths", (8, 12, 16))))
    tree = load_rig_tree(params.get("rig", {}).get("model_path", "models/rig_model.joblib"))  # the ESP32's
    preds, fails = [], []
    for i, failures, nuisances in fan_scenarios(n_fans, days, seed=cfg.get("seed", 0)):
        hours, f = simulate_fan_life(tree, days, failures, seed=100 + i, nuisances=nuisances)
        p = predict_fan(model, hours)
        p["machineID"], f["machineID"] = FAN_ID + i, FAN_ID + i
        preds.append(p)
        fails.append(f)
    pred, fail = pd.concat(preds, ignore_index=True), pd.concat(fails, ignore_index=True)
    metrics["fans"] = evaluate_fans(pred, fail)
    model_path = cfg.get("model_path", "models/bridge_model.joblib")
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": BRIDGE_FEATURES}, model_path)
    with open(cfg.get("metrics_path", "models/bridge_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=float)
    return {"metrics": metrics, "model": model, "pred": pred, "fails": fail}


def log_fan(port: str, baud: int, path: str) -> None:
    """Read the board forever and write one row per hour (Ctrl+C to stop)."""
    import time

    from pdm.rig_stream import SerialLink

    link, log = SerialLink(port, baud), FanHourLog(path)
    print(f"logging {port} into {path}, one row per hour (Ctrl+C to stop)")
    try:
        while True:
            for w in link.poll():
                if row := log.add(w):
                    print(f"{row['datetime']:%Y-%m-%d %H:00}  {row['rotate']:.0f} rpm  "
                          f"{row['vibration']:.3f} g  alarms rot {row['alarm_rotate']:.0%} "
                          f"vib {row['alarm_vibration']:.0%}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        log.flush()
        link.close()


def main() -> None:
    import argparse

    from pdm.config import load_params
    from pdm.rig_stream import BAUD

    parser = argparse.ArgumentParser(description="Train the bridge model on Azure, test it on fan lives.")
    parser.add_argument("command", nargs="?", choices=["train", "log"], default="train")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--fans", type=int, default=6)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=BAUD)
    parser.add_argument("--out", default="data/rig/fan_hours.csv")
    args = parser.parse_args()
    if args.command == "log":
        log_fan(args.port, args.baud, args.out)
        return
    out = run(load_params(args.params), args.fans, args.days)
    m = out["metrics"]
    print("bridge model (machine-independent features), trained on the 100 Azure machines")
    print(f"  depth chosen on validation: {m['max_depth']}  (val macro F1 {m['val_macro_f1_by_depth']})")
    t = m["test"]
    print(f"  Azure test: macro F1 {t['macro_f1']:.3f}  precision {t['macro_precision']:.3f}  "
          f"recall {t['macro_recall']:.3f}")
    f = m["fans"]
    print(f"\nsimulated fan lives ({args.fans} fans x {args.days} days, failure time known in advance):")
    print(f"  failures caught in the 24 h before: {f['caught']}/{f['failures']}, "
          f"median warning {f['median_lead_h']:.0f} h, right part {f['right_part']}/{f['failures']}")
    print(f"  hours flagged away from any failure (false alarms): {f['false_alarm_rate']:.1%}"
          f"  (each fan also had 1-3 days of a mild fault that never failed)")
    for fault, r in f["by_fault"].items():
        print(f"    {fault:<13} caught {r['sum']}/{r['count']}")


if __name__ == "__main__":
    main()
