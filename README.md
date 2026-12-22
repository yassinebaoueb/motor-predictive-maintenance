<div align="center">

# Motor Predictive Maintenance

**An AI system that listens to an electric motor, says what is wrong, how healthy it is and why,<br>
slows the motor down by itself before it breaks, and warns the owner on Telegram.**

[![CI](https://github.com/yassinebaoueb/motor-predictive-maintenance/actions/workflows/ci.yml/badge.svg)](https://github.com/yassinebaoueb/motor-predictive-maintenance/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![ESP32](https://img.shields.io/badge/edge%20AI-ESP32-E7352C?logo=espressif&logoColor=white)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![n8n](https://img.shields.io/badge/alerts-n8n%20%2B%20Telegram-EA4B71?logo=n8n&logoColor=white)
![Tests](https://img.shields.io/badge/tests-109%20passing-2EA44F)

[Results](#results) · [Architecture](#architecture) · [Quick start](#quick-start) · [Run the ESP32 without hardware](#run-the-esp32-without-hardware) · [Dashboard](#dashboard) · [Hardware](#hardware) · [Repository layout](#repository-layout)

</div>

https://github.com/user-attachments/assets/ffe8c1bf-dbb8-4277-ab61-89806f1346b4

## At a glance

<p align="center"><a href="#hardware"><img src="docs/figures/rig.jpg" alt="The real ESP32 motor rig" width="70%"></a><br><sub><b>The hardware:</b> ESP32, MPU6050 vibration sensor, ACS712 current sensor, L298N driver, DC motor, LEDs and buzzer.</sub></p>

<p align="center"><img src="docs/figures/dashboard_live.jpg" alt="Dashboard: live monitor"><br><sub><b>Dashboard, live monitor:</b> a real machine replayed hour by hour up to its failure: health 12 %, motor stopped, failing part (comp2) named and confirmed by the expert system.</sub></p>

<p align="center"><img src="docs/figures/dashboard_rig.jpg" alt="Dashboard: ESP32 motor rig"><br><sub><b>Dashboard, motor rig (ESP32):</b> friction diagnosed, the motor slowed to 50 %, spectrum bands following the speed, decision log and alerts.</sub></p>

<p align="center"><img src="docs/figures/dashboard_bridge.jpg" alt="Dashboard: fan to fleet bridge"><br><sub><b>Dashboard, fan → fleet:</b> the fleet model on 30 days of a fan: 12 / 12 failures caught, a median of 41 h before.</sub></p>

<p align="center"><img src="docs/figures/dashboard_fleet.jpg" alt="Dashboard: fleet of 100 machines"><br><sub><b>Dashboard, fleet:</b> 100 machines, riskiest first: health, speed command, prediction, expert check and what really failed.</sub></p>

---

## Why

An unplanned motor failure stops a production line. Classic maintenance is either **too early**
(replacing healthy parts on a calendar) or **too late** (repairing after the breakdown).
Predictive maintenance watches the machine and acts **only when the data says so**.

This project does it on two levels, from a tiny DC motor to a fleet of 100 industrial machines:

| | Level 1: on the motor (edge AI) | Level 2: on the fleet (PC) |
| --- | --- | --- |
| **Where** | ESP32 microcontroller, every second | Python, every hour |
| **Sees** | vibration (MPU6050) and current (ACS712) | hourly telemetry, errors, maintenance history |
| **Answers** | *What is wrong right now?* (6 states) | *Will it fail within 24 h, and which part?* |
| **Acts** | slows down or stops the motor, LEDs, buzzer | dashboard, Telegram alert to the owner |
| **Model** | Decision Tree exported to C (11 nodes) | Random Forest trained on 100 Azure machines |

> AI Foundations project, 4th year Computer Science, 2026-2027. Topic 5: anomaly detection in sensor data.

## Highlights

- **Five AI techniques from the course in one system**, each doing a real job:

  | Capability | Technique | Course chapter |
  | --- | --- | --- |
  | Fault diagnosis | Decision Tree, KNN, Logistic Regression, Random Forest | Ch. 5 classification |
  | Health score 0-100 % and speed command | Mamdani fuzzy inference (scikit-fuzzy, and in C on the ESP32) | Ch. 3 fuzzy logic |
  | Explanation of every decision | Expert system with forward chaining | Ch. 2 knowledge-based systems |
  | Unknown-fault detection | K-Means "normal" profile, distance to centroid | Ch. 5 clustering |
  | Structure of the data | PCA: variance kept, what each component means | Ch. 5 dimensionality reduction |

- **Edge AI:** the Decision Tree is exported from Python to plain C (`pdm.export_c`) and runs on the ESP32
  with an on-board FFT, order tracking (the frequency bands follow the motor speed) and a fuzzy controller.
- **Closes the loop:** the board slows the motor down on a warning and stops it on a critical fault, by itself.
- **Bridges two worlds:** the fan's hourly measurements become rows in the Azure format, and the fleet
  model, trained on other machines, reads them through each sensor's drift from the machine's own normal.
- **Runs without hardware:** the full firmware runs in the free Wokwi simulator.
- **Engineering discipline:** time-based train / validation / test split with a 24 h gap (no leakage),
  every setting in `params.yaml`, 109 automated tests (Python and the C core) on GitHub Actions.

## Results

All scores are on a **held-out test set the models never saw** (macro-F1 = the average F1 over the classes,
so the rare failure classes count as much as the normal one).

| Model | Data | Test macro-F1 | Notes |
| --- | --- | --- | --- |
| Fleet Random Forest | Azure PdM, 100 machines, test period Sep-Dec 2015 (293,500 machine-hours) | **0.956** | predicts which of 4 components fails within 24 h |
| Bridge model (fan → fleet) | Azure, machine-independent drift features | **0.929** | on simulated fan lives: **12/12 failures caught, median 41 h before**, right part 12/12, 8 % of normal hours flagged |
| ESP32 Decision Tree (depth 4, 11 nodes) | motor-rig simulator, 6 states, 3,600 windows | **0.945** | fits in a few hundred bytes of C |
| Rig Random Forest (reference) | same | 0.942 | the tiny tree matches the forest |

<p align="center">
  <img src="docs/figures/fleet_model.png" alt="Confusion matrix and feature importance of the fleet Random Forest" width="900">
</p>

The errors in the last 24 h and the drift of voltage and vibration are what announce a failure;
the confusion matrix shows the model rarely mixes up the failing component.

## Architecture

```mermaid
flowchart LR
    subgraph L1["Level 1 · ESP32, every second"]
        S["MPU6050 vibration<br>ACS712 current"] --> F["13 features<br>RMS, crest, kurtosis,<br>6 FFT bands, current, rpm"]
        F --> T["Decision Tree<br>(model.h)"]
        T --> Z["Fuzzy health<br>+ speed command"]
        Z --> M["PWM → L298N → motor<br>slow down / stop"]
        Z --> A["LEDs · buzzer · ACK"]
    end
    subgraph L2["Level 2 · PC"]
        AZ["Azure fleet data<br>100 machines"] --> RF["Random Forest<br>fuzzy · expert system<br>K-Means · PCA"]
        RF --> D["Streamlit dashboard"]
        H["Fan hourly rows<br>(drift vs own normal)"] --> B["Bridge model<br>failure within 24 h?"]
        B --> D
    end
    Z -- "USB stream" --> H
    D --> N["n8n → Telegram<br>owner alert"]
```

**One system, two levels.** The ESP32 decides every second what is wrong and protects the motor.
Every hour its measurements become one row in the Azure format, and the fleet model predicts whether a
failure comes within 24 h and on which part (`src/pdm/bridge.py`). It reads what carries over between
machines: each sensor's drift from the machine's own normal (z-score, learnt in the fan's first 48 h)
and the recent alarms, turned into error codes.

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/yassinebaoueb/motor-predictive-maintenance.git
cd motor-predictive-maintenance
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .
pytest -q                          # 109 tests
```

Train and explore (the Azure dataset is downloaded automatically from Kaggle):

```bash
python -m pdm.train            # download, build features, train, evaluate -> models/metrics.json
python -m pdm.monitor -n 3     # the 3 riskiest test hours: prediction, fuzzy health, speed, explanation
python -m pdm.analysis         # PCA
python -m pdm.anomaly          # K-Means without labels vs the Random Forest
python -m pdm.rig_models       # motor-rig models: Decision Tree for the ESP32, Random Forest, K-Means
python -m pdm.export_c         # write the tree to firmware/esp32_pdm/model.h
python -m pdm.bridge           # fan -> fleet bridge, tested on simulated fan lives
streamlit run dashboard/app.py # dashboard on http://localhost:8501
```

Every setting (split dates, features, model, hyperparameters) lives in [`params.yaml`](params.yaml).
Use another one with `PDM_PARAMS=path/to/params.yaml`.

## Notebooks

The analysis, step by step. Each one opens in Google Colab, nothing to install.

| # | Notebook | What it shows | |
| --- | --- | --- | --- |
| 1 | EDA and cleaning | the 5 Azure tables (telemetry, errors, maintenance, failures, machines): types, missing values, duplicates | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yassinebaoueb/motor-predictive-maintenance/blob/main/notebooks/01_eda_cleaning.ipynb) |
| 2 | Visualisation | sensor distributions, errors, maintenance and failures per component | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yassinebaoueb/motor-predictive-maintenance/blob/main/notebooks/02_eda_visualisation.ipynb) |
| 3 | Time series | one machine's sensors over the whole year | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yassinebaoueb/motor-predictive-maintenance/blob/main/notebooks/03_eda_time_series.ipynb) |
| 4 | Before a failure | the sensors in the 48 hours before each failure | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yassinebaoueb/motor-predictive-maintenance/blob/main/notebooks/04_eda_before_failure.ipynb) |
| 5 | Correlations | correlations between sensors, errors and machine properties | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yassinebaoueb/motor-predictive-maintenance/blob/main/notebooks/05_eda_correlations.ipynb) |
| 6 | Features | telemetry rolling windows (3 h, 24 h), error counts, time since maintenance | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yassinebaoueb/motor-predictive-maintenance/blob/main/notebooks/06_features.ipynb) |
| 7 | First model | time-based split, baseline, a first Decision Tree | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yassinebaoueb/motor-predictive-maintenance/blob/main/notebooks/07_first_model.ipynb) |
| 8 | Model comparison | undersampling, KNN, Logistic Regression and reference models compared | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yassinebaoueb/motor-predictive-maintenance/blob/main/notebooks/08_model_comparison.ipynb) |
| 9 | Model selection | Decision Tree, Random Forest, HistGradientBoosting and KNN tuned on validation, final model | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yassinebaoueb/motor-predictive-maintenance/blob/main/notebooks/09_model_selection.ipynb) |

## Run the ESP32 without hardware

The firmware runs in the free [Wokwi](https://wokwi.com) simulator: open a new ESP32 project, paste
`esp32_pdm.ino`, `diagram.json`, `pdm_core.c/.h` and `model.h`, and press play. Press **FAULT** to inject
the next fault, turn **SEVERITY**, and watch the board diagnose it, light the LEDs, sound the buzzer and
slow the motor down (**ACK** silences, **RESET** restarts after a stop). Step by step:
[firmware/esp32_pdm/README.md](firmware/esp32_pdm/README.md).

What the board does every second:

1. reads 1,024 samples of vibration and current at 1,024 Hz;
2. computes 13 features, including 6 FFT bands that **follow the motor speed** (the speed is measured
   from the current ripple of the commutator), so a fault keeps its signature when the motor slows down;
3. runs the Decision Tree → state and confidence (normal, imbalance, misalignment, looseness, friction, overload);
4. runs the fuzzy controller → health % and speed %;
5. drives the motor: full speed, slow down, or stop until RESET;
6. reports on the LEDs, the buzzer and the serial port.

## Dashboard

```bash
streamlit run dashboard/app.py
```

<table>
  <tr>
    <td width="50%"><img src="docs/figures/dashboard_live.jpg" alt="Live monitor: a machine replayed up to its failure, health 12 %, motor stopped, component 2 predicted"><br><sub><b>Live monitor:</b> a real machine replayed hour by hour: as the failure approaches, the health drops to 12 %, the motor is stopped and the failing part (comp2) is named, confirmed by the expert system.</sub></td>
    <td width="50%"><img src="docs/figures/dashboard_rig.jpg" alt="Motor rig tab: friction diagnosed with 100 % confidence, health 50 %, motor slowed to 50 %"><br><sub><b>Motor rig (ESP32):</b> friction diagnosed (100 % sure), the motor slowed to 50 %, the spectrum bands following the speed, the decision log and the alerts.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/figures/dashboard_bridge.jpg" alt="Fan to fleet: 12 of 12 failures caught, 41 h before, on a simulated 30-day fan life"><br><sub><b>Fan → fleet:</b> the fleet model on 30 days of a fan: it warns before each real failure and reads the drift from the fan's own normal.</sub></td>
    <td width="50%"><img src="docs/figures/dashboard_fleet.jpg" alt="Fleet view: 100 machines, riskiest first, with health, speed command, prediction, expert check and ground truth"><br><sub><b>Fleet:</b> 100 machines, riskiest first: health, speed command, prediction, expert check, and what really failed.</sub></td>
  </tr>
</table>

| Tab | What you see |
| --- | --- |
| **Live monitor** | one machine's real hourly readings replayed up to its failure: gauge, charts, alert log, K-Means cluster |
| **Motor rig (ESP32)** | the firmware's loop live: signals, spectrum, diagnosis, fuzzy health, the motor slowed down or stopped. Source: simulator, real ESP32 over USB, or a recorded session |
| **Fan → fleet** | the bridge: probability of failure within 24 h on a simulated 30-day fan life, and on the real fan's logged hours |
| **Fleet** | every machine at a chosen hour, riskiest first, with health, speed command, prediction and expert check |
| **Machine** | health, failure probability, sensor drift, the rules that fired, 7 days of history |
| **Analytics** | validation and test scores, confusion matrix, feature importance, PCA and K-Means sections |

## Alerts

Workers on site **hear the buzzer and see the LEDs** and press **ACK**. The owner, anywhere, gets a
**Telegram message** on every status change, when the floor acknowledges, and a reminder if nobody does
within 2 minutes (PC → n8n → Telegram bot, all free and self-hosted). Setup in 15 minutes:
[automation/README.md](automation/README.md).

## Hardware

Optional: everything above runs without it. The real rig costs about 70-90 TND:

<p align="center">
  <img src="docs/figures/rig.jpg" alt="The real rig: ESP32, MPU6050 on the motor mount, ACS712, L298N and the DC fan on a wooden base" width="750">
  <br><em>The real rig: the fan (left) with the MPU6050 on its mount, the ESP32 (top), the L298N driver (right),
  the ACS712 current sensor (bottom right), LEDs and buzzer.</em>
</p>


| Part | Role |
| --- | --- |
| ESP32 DevKit V1 | runs the AI, drives the motor |
| MPU6050 (GY-521) | vibration (accelerometer, ±4 g) |
| ACS712-05B | motor current (and speed, from the commutator ripple) |
| L298N | motor driver, 20 kHz PWM |
| DC motor + propeller, 12 V adapter | the machine being watched |
| 3 LEDs, passive buzzer, 3 push buttons | status, alarm, FAULT / RESET / ACK |

Wiring: [docs/wiring.md](docs/wiring.md) · hardware runbook with multimeter checks: [docs/monday_runbook.md](docs/monday_runbook.md)
· recording real data and retraining on your own motor: [firmware/esp32_pdm/README.md](firmware/esp32_pdm/README.md).

## Repository layout

```
src/pdm/              Python package
  data, features, split, models, train, evaluate, predict   fleet pipeline
  health (fuzzy), expert (forward chaining), monitor         health score and explanations
  analysis (PCA), anomaly (K-Means), analytics, fleet         analysis and dashboard views
  rig, rig_models, rig_health, rig_monitor, rig_stream        motor rig: simulator, models, ESP32 link
  export_c, bridge, alerts                                    C export, fan -> fleet, Telegram alerts
notebooks/            9 Colab notebooks, EDA to model selection
firmware/esp32_pdm/   ESP32 sketch, portable C core (FFT, features, fuzzy), model.h, Wokwi circuit
dashboard/            Streamlit dashboard
automation/           n8n workflow for the Telegram alerts
models/               metrics of every model (the trained models are rebuilt, not committed)
docs/                 wiring, hardware runbook, glossary, figures, dashboard screenshots, rig photo
tests/                109 pytest tests, including the C core compiled and checked against Python
params.yaml           every setting of the pipeline
```

## Datasets

- **[Microsoft Azure Predictive Maintenance](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance)**
  (Kaggle): hourly telemetry of 100 machines over 2015, with errors, maintenance, failures by component
  and machine age. Downloaded automatically, not committed.
- **Motor rig:** a physics-based simulator of the 6 motor states (`src/pdm/rig.py`, also in C for the
  ESP32); recordings from the real rig go to `data/rig/`.

Details: [data/README.md](data/README.md).

## Limitations and next steps

- The Azure dataset is itself simulated, and the rig faults are induced on purpose (added mass,
  loose mount, friction); the scores are a proof of concept, not a field validation.
- A small motor does not wear out in weeks, so time-to-failure is learnt from the fleet data and shown on
  the rig as a health trend.
- The rig is built and its sensors are validated; the ESP32 tree is currently trained on the rig
  simulator, and **retraining it on recordings from the real motor** (`python -m pdm.rig_models --real`)
  is the next step.

## Author

**Yassine Baouab**, 4th year Computer Science, AI Foundations 2026-2027.

- 📧 Email: [yassinebaoueb736@gmail.com](mailto:yassinebaoueb736@gmail.com)
- 💼 LinkedIn: [linkedin.com/in/yassine-baoueb](https://www.linkedin.com/in/yassine-baoueb/)
- 🐙 GitHub: [@yassinebaoueb](https://github.com/yassinebaoueb)

Questions, feedback or internship opportunities: feel free to reach out.
