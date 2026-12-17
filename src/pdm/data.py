"""Download and load the 5 tables of the Azure predictive maintenance dataset."""

import shutil
from pathlib import Path

import pandas as pd

DATASET = "arnabbiswas1/microsoft-azure-predictive-maintenance"
TABLES = ["telemetry", "errors", "maint", "failures", "machines"]
SENSORS = ["volt", "rotate", "pressure", "vibration"]
ERRORS = ["error1", "error2", "error3", "error4", "error5"]
COMPONENTS = ["comp1", "comp2", "comp3", "comp4"]


def csv_path(raw_dir: str | Path, table: str) -> Path:
    return Path(raw_dir) / f"PdM_{table}.csv"


def ensure_raw(raw_dir: str | Path) -> Path:
    """Download the CSVs into raw_dir once; later runs reuse the local copy."""
    raw_dir = Path(raw_dir)
    if all(csv_path(raw_dir, t).exists() for t in TABLES):
        return raw_dir
    import kagglehub

    source = Path(kagglehub.dataset_download(DATASET))
    raw_dir.mkdir(parents=True, exist_ok=True)
    for t in TABLES:
        shutil.copy(csv_path(source, t), csv_path(raw_dir, t))
    return raw_dir


def load_raw(raw_dir: str | Path) -> dict[str, pd.DataFrame]:
    tables = {}
    for t in TABLES:
        dates = None if t == "machines" else ["datetime"]
        tables[t] = pd.read_csv(csv_path(raw_dir, t), parse_dates=dates)
    return tables
