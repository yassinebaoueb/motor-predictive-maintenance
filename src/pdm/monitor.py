"""Join the three AI parts for each hourly reading.

classifier (which component will fail) -> fuzzy health score and speed command
-> expert system (is the prediction backed by sensors and error codes, what to do, and why).
"""

import pandas as pd

from pdm.data import SENSORS
from pdm.expert import diagnose
from pdm.features import NO_FAILURE
from pdm.health import FuzzyHealth


def sensor_baseline(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Mean and std of each 24 h sensor mean during normal hours (label 'none')."""
    normal = df[df["label"] == NO_FAILURE]
    return {s: {"mean": float(normal[f"{s}_mean_24h"].mean()), "std": float(normal[f"{s}_mean_24h"].std())}
            for s in SENSORS}


def add_z_scores(df: pd.DataFrame, baseline: dict) -> pd.DataFrame:
    out = df.copy()
    for s, b in baseline.items():
        out[f"{s}_z"] = (out[f"{s}_mean_24h"] - b["mean"]) / b["std"]
    return out


def assess(bundle: dict, df: pd.DataFrame, fuzzy: FuzzyHealth | None = None) -> pd.DataFrame:
    """One row per reading: prediction, failure probability, health, speed, diagnosis, explanation."""
    fuzzy = fuzzy or FuzzyHealth()
    model, features = bundle["model"], bundle["features"]
    data = add_z_scores(df, bundle["baseline"])

    proba = model.predict_proba(data[features])
    classes = list(model.classes_)
    failure_prob = 1 - proba[:, classes.index(NO_FAILURE)]
    predictions = model.predict(data[features])
    z_cols = [f"{s}_z" for s in SENSORS]
    error_cols = [f"error{i}_count_24h" for i in range(1, 6)]

    results = []
    for row, pred, p in zip(data.to_dict("records"), predictions, failure_prob, strict=True):
        deviation = max(abs(row[c]) for c in z_cols)
        h = fuzzy.score(p, deviation, sum(row[c] for c in error_cols))
        inference = diagnose(row, pred, h.level, h.command)
        results.append({
            "machineID": row["machineID"],
            "datetime": row["datetime"],
            "prediction": pred,
            "failure_prob": round(float(p), 3),
            "deviation": round(float(deviation), 2),
            "health": h.health,
            "speed": h.speed,
            "level": h.level,
            "command": h.command,
            "status": inference.status(pred) if pred != NO_FAILURE else "none",
            "actions": inference.actions(),
            "explanation": inference.explanation(),
        })
    return pd.DataFrame(results, index=df.index)


def failure_probability(bundle: dict, df: pd.DataFrame) -> pd.Series:
    """1 - P(none) for every reading (fast: one predict_proba call)."""
    proba = bundle["model"].predict_proba(df[bundle["features"]])
    none_idx = list(bundle["model"].classes_).index(NO_FAILURE)
    return pd.Series(1 - proba[:, none_idx], index=df.index)


def examples(bundle: dict, df: pd.DataFrame, n_risky: int = 2) -> pd.DataFrame:
    """A varied demo set: the riskiest readings (one per machine), a borderline one and a healthy one."""
    p = failure_probability(bundle, df)
    risky = p.sort_values(ascending=False).groupby(df["machineID"]).head(1).head(n_risky).index
    borderline = (p - 0.5).abs().idxmin()
    z = add_z_scores(df, bundle["baseline"])[[f"{s}_z" for s in SENSORS]].abs().max(axis=1)
    healthy = z[p < 0.01].idxmin()
    return df.loc[[*risky, borderline, healthy]]


def main() -> None:
    import argparse

    from pdm.config import load_params
    from pdm.predict import load_bundle

    parser = argparse.ArgumentParser(description="Assess example hours of the test period.")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("-n", type=int, default=2, help="number of high-risk machines to show")
    args = parser.parse_args()

    params = load_params(args.params)
    bundle = load_bundle(params["output"]["model_path"])
    df = pd.read_parquet(params["data"]["features_path"])
    test = df[df["datetime"] >= pd.Timestamp(params["split"]["test_start"])]
    for _, r in assess(bundle, examples(bundle, test, args.n)).iterrows():
        print(f"\nmachine {r.machineID} at {r.datetime}: predicted {r.prediction} ({r.status})")
        print(f"  failure prob {r.failure_prob} | health {r.health}% ({r.level})"
              f" | speed {r.speed}% ({r.command})")
        print("  actions: " + (", ".join(r.actions) or "none"))
        for line in r.explanation:
            print("  - " + line)


if __name__ == "__main__":
    main()
