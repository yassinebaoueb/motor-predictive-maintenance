# Data

| Folder | Content | In git? |
| --- | --- | --- |
| `raw/` | Public datasets, downloaded by `notebooks/01_eda_cleaning.ipynb` | No |
| `rig/` | Our own Arduino recordings (`python -m pdm.acquisition ...`) | Yes, small CSVs |

## Public datasets

- Main: [Microsoft Azure Predictive Maintenance (Kaggle)](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance): hourly telemetry (volt, rotate, pressure, vibration) for 100 machines over 2015, plus errors, maintenance, failures by component and machine age. Simulated data.
- Vibration fault classes: [Mechanical faults in rotating machinery (Mendeley, CC BY 4.0)](https://data.mendeley.com/datasets/zx8pfhdtnb/3): normal, unbalance, misalignment, looseness from accelerometers at 25 kHz.
- Backup / comparison: [AI4I 2020 (UCI 601)](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).
