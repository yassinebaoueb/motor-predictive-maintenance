"""Models on the simulated rig windows: the Decision Tree that runs on the ESP32, a Random Forest
reference, and K-Means without labels.

Three independent simulated sets (different seeds): train, validation (to choose the tree depth)
and test (used once). The tree stays small on purpose: it is exported to C in the next lesson.

Run from the repo root:
    python -m pdm.rig_models
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score, confusion_matrix, silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from pdm.evaluate import evaluate
from pdm.rig import RIG_FEATURES, RIG_LABEL, STATES, simulate_dataset


def rig_sets(cfg: dict) -> dict[str, pd.DataFrame]:
    seeds, n = cfg["seeds"], cfg["n_per_state"]
    return {name: simulate_dataset(n[name], seeds[name]) for name in ("train", "val", "test")}


def tune_tree(train: pd.DataFrame, val: pd.DataFrame,
              depths) -> tuple[DecisionTreeClassifier, pd.DataFrame]:
    """Fit one tree per depth and keep the smallest one within 0.005 macro F1 of the best on validation:
    on a microcontroller a smaller tree is worth a tiny loss."""
    rows, trees = [], {}
    for d in depths:
        tree = DecisionTreeClassifier(max_depth=d, random_state=0).fit(train[RIG_FEATURES], train[RIG_LABEL])
        trees[d] = tree
        rows.append({"max_depth": d, "nodes": tree.tree_.node_count,
                     "val_macro_f1": evaluate(tree, val[RIG_FEATURES], val[RIG_LABEL])["macro_f1"]})
    table = pd.DataFrame(rows)
    good = table[table["val_macro_f1"] >= table["val_macro_f1"].max() - 0.005]
    return trees[int(good.sort_values("nodes").iloc[0]["max_depth"])], table


def kmeans_states(train: pd.DataFrame, test: pd.DataFrame, ks=range(2, 9), seed: int = 0) -> dict:
    """K-Means on the standardised window features, labels never used for fitting.
    Returns the silhouette per k, the chosen k, the adjusted Rand index against the true states on the
    test windows (1 = same grouping, 0 = random) and the crosstab true state x cluster."""
    scaler = StandardScaler().fit(train[RIG_FEATURES])
    x_train, x_test = scaler.transform(train[RIG_FEATURES]), scaler.transform(test[RIG_FEATURES])
    sil = {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x_train)
        sil[k] = float(silhouette_score(x_train, km.labels_))
    best = max(sil, key=sil.get)
    km = KMeans(n_clusters=best, n_init=10, random_state=seed).fit(x_train)
    clusters = km.predict(x_test)
    return {"silhouette": sil, "k": best, "ari": float(adjusted_rand_score(test[RIG_LABEL], clusters)),
            "crosstab": pd.crosstab(test[RIG_LABEL], clusters).reindex(STATES),
            "scaler": scaler, "kmeans": km}


def run(params: dict, real_dir: str | None = None) -> dict:
    """Train on simulated windows, or on windows recorded on the real motor (`real_dir`, made by
    `python -m pdm.rig_stream record`), split per recording in time order."""
    cfg = params["rig"]
    if real_dir:
        from pdm.rig_stream import load_recordings, split_recordings

        sets = split_recordings(load_recordings(real_dir))
    else:
        sets = rig_sets(cfg)
    train, val, test = sets["train"], sets["val"], sets["test"]
    tree, depth_table = tune_tree(train, val, cfg["tree_depths"])
    forest = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)
    forest.fit(train[RIG_FEATURES], train[RIG_LABEL])
    km = kmeans_states(train, test)

    metrics = {
        "data": f"real recordings in {real_dir}" if real_dir else "simulated",
        "windows": {name: len(df) for name, df in sets.items()},
        "tree_depths": depth_table.to_dict(orient="records"),
        "tree": {"max_depth": tree.get_depth(), "nodes": int(tree.tree_.node_count),
                 "test": evaluate(tree, test[RIG_FEATURES], test[RIG_LABEL])},
        "random_forest": {"test": evaluate(forest, test[RIG_FEATURES], test[RIG_LABEL])},
        "kmeans": {"k": km["k"], "silhouette": km["silhouette"], "test_adjusted_rand": km["ari"]},
    }
    if real_dir and Path(cfg["model_path"]).exists():
        # "before": the tree we had (trained on simulated windows) on the same real test windows
        old = joblib.load(cfg["model_path"])
        metrics["previous_tree_on_real_test"] = evaluate(old["model"], test[old["features"]], test[RIG_LABEL])
    Path(cfg["model_path"]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": tree, "features": RIG_FEATURES, "states": STATES,
                 "kmeans": km["kmeans"], "scaler": km["scaler"]}, cfg["model_path"])
    with open(cfg["metrics_path"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=float)
    return {"metrics": metrics, "tree": tree, "test": test, "crosstab": km["crosstab"]}


def main() -> None:
    import argparse

    from pdm.config import load_params

    parser = argparse.ArgumentParser(description="Train the rig models on simulated windows.")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--real", metavar="DIR", help="train on real recordings (e.g. data/rig/real)")
    args = parser.parse_args()
    out = run(load_params(args.params), args.real)
    m, tree, test = out["metrics"], out["tree"], out["test"]

    print(f"{m['data']}: {m['windows']}")
    print("\nDecision Tree depth, chosen on validation:")
    for r in m["tree_depths"]:
        print(f"  depth {r['max_depth']}: {r['nodes']:>3} nodes, val macro F1 {r['val_macro_f1']:.3f}")
    t, rf = m["tree"], m["random_forest"]["test"]
    print(f"\nchosen tree: depth {t['max_depth']}, {t['nodes']} nodes")
    print(f"test macro F1: tree {t['test']['macro_f1']:.3f} | random forest (200 trees) {rf['macro_f1']:.3f}")
    if "previous_tree_on_real_test" in m:
        print(f"before (the previous tree, e.g. trained on simulation) on the same real test windows: "
              f"macro F1 {m['previous_tree_on_real_test']['macro_f1']:.3f}")
    cm = confusion_matrix(test[RIG_LABEL], tree.predict(test[RIG_FEATURES]), labels=STATES)
    print("\ntree confusion matrix on the test windows (rows = true state):")
    print(pd.DataFrame(cm, index=STATES, columns=STATES).to_string())

    k = m["kmeans"]
    sil = "  ".join(f"k={a}: {b:.2f}" for a, b in k["silhouette"].items())
    print(f"\nK-Means without labels, silhouette: {sil}")
    print(f"chosen k = {k['k']}, adjusted Rand index vs the true states (test) = "
          f"{k['test_adjusted_rand']:.2f}")
    print(out["crosstab"].to_string())
    print(f"\nsaved {Path(load_params(args.params)['rig']['model_path'])}")


if __name__ == "__main__":
    main()
