"""Turn the 5 raw tables into one hourly feature table with a label."""

import pandas as pd

from pdm.data import COMPONENTS, ERRORS, SENSORS

ID_COLUMNS = ["machineID", "datetime"]
LABEL = "label"
NO_FAILURE = "none"


def add_rolling(tel: pd.DataFrame, windows=(3, 24)) -> pd.DataFrame:
    tel = tel.sort_values(ID_COLUMNS).reset_index(drop=True)
    for w in windows:
        for s in SENSORS:
            roll = tel.groupby("machineID")[s].rolling(w, min_periods=w)
            tel[f"{s}_mean_{w}h"] = roll.mean().reset_index(level=0, drop=True)
            tel[f"{s}_std_{w}h"] = roll.std().reset_index(level=0, drop=True)
    return tel


def add_errors(tel: pd.DataFrame, errors: pd.DataFrame, window: int = 24) -> pd.DataFrame:
    err = pd.get_dummies(errors["errorID"]).reindex(columns=ERRORS, fill_value=0).astype(int)
    err[ID_COLUMNS] = errors[ID_COLUMNS]
    err = err.groupby(ID_COLUMNS)[ERRORS].sum().reset_index()
    tel = tel.merge(err, on=ID_COLUMNS, how="left")
    tel[ERRORS] = tel[ERRORS].fillna(0)
    for e in ERRORS:
        roll = tel.groupby("machineID")[e].rolling(window, min_periods=1)
        tel[f"{e}_count_{window}h"] = roll.sum().reset_index(level=0, drop=True)
    return tel


def add_days_since(tel: pd.DataFrame, maint: pd.DataFrame) -> pd.DataFrame:
    """Days since each component was last replaced, never counting the current hour (no leakage)."""
    tel = tel.sort_values("datetime")
    for c in COMPONENTS:
        rep = maint[maint["comp"] == c][ID_COLUMNS]
        rep = rep.rename(columns={"datetime": f"last_{c}"}).sort_values(f"last_{c}")
        tel = pd.merge_asof(tel, rep, left_on="datetime", right_on=f"last_{c}", by="machineID",
                            direction="backward", allow_exact_matches=False)
        tel[f"days_since_{c}"] = (tel["datetime"] - tel[f"last_{c}"]).dt.total_seconds() / 86400
        tel = tel.drop(columns=f"last_{c}")
    return tel.sort_values(ID_COLUMNS).reset_index(drop=True)


def add_machine_info(tel: pd.DataFrame, machines: pd.DataFrame) -> pd.DataFrame:
    tel = tel.merge(machines, on="machineID", how="left")
    return pd.get_dummies(tel, columns=["model"], dtype=int)


def add_label(tel: pd.DataFrame, failures: pd.DataFrame, horizon_hours: int = 24) -> pd.DataFrame:
    """Label = component that fails within the next `horizon_hours`, else 'none'."""
    f = failures.rename(columns={"datetime": "fail_time", "failure": "fail_comp"}).sort_values("fail_time")
    tel = pd.merge_asof(tel.sort_values("datetime"), f, left_on="datetime", right_on="fail_time",
                        by="machineID", direction="forward",
                        tolerance=pd.Timedelta(hours=horizon_hours - 1))
    tel[LABEL] = tel["fail_comp"].fillna(NO_FAILURE)
    tel = tel.drop(columns=["fail_time", "fail_comp"])
    return tel.sort_values(ID_COLUMNS).reset_index(drop=True)


def build_features(tables: dict[str, pd.DataFrame], windows=(3, 24), horizon_hours: int = 24) -> pd.DataFrame:
    tel = add_rolling(tables["telemetry"], windows)
    tel = add_errors(tel, tables["errors"])
    tel = add_days_since(tel, tables["maint"])
    tel = add_machine_info(tel, tables["machines"])
    tel = add_label(tel, tables["failures"], horizon_hours)
    return tel.dropna().reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in [*ID_COLUMNS, LABEL]]
