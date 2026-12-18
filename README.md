# Motor Predictive Maintenance

AI system that watches a DC motor through vibration and current sensors, **diagnoses what is wrong**, gives a **health score**, **explains why**, and **slows the motor down by itself** when the risk is critical. Trained on public industrial data, then run on an ESP32 (Wokwi simulator, real rig optional).

> AI Foundations project, 4th year Computer Science, 2026-2027. Topic 5: anomaly detection in sensor data.

## Goal

> Work in progress: built step by step over 14 days. The table below is the target, not what exists yet.

| Planned capability | Technique | Course chapter |
| --- | --- | --- |
| Fault diagnosis (normal, imbalance, loose mount, friction, overload) | Decision Tree, KNN, Logistic Regression / Naive Bayes (+ Random Forest reference) | Ch. 5 classification |
| Health score 0-100 % and speed command | Mamdani fuzzy inference (scikit-fuzzy) | Ch. 3 fuzzy logic |
| Explanation of the diagnosis | Expert system with forward chaining | Ch. 2 knowledge-based systems |
| Unknown-fault detection | K-Means "normal" profile, distance to centroid | Ch. 5 clustering |
| Time to failure | Regression on time-to-failure labels | Ch. 5 regression |
| On-device inference | Decision Tree exported to C by `pdm.export_c` (11 nodes, plain if/else) | Edge AI |

## Architecture

```
MPU6050 + ACS712 ──> ESP32 (on the board, every second)
                       ├─ features: RMS, crest, kurtosis, FFT bands, current
                       ├─ Decision Tree (model.h, exported from Python)
                       ├─ fuzzy health + speed
                       └─ PWM ──> L298N ──> DC motor   (slow down / stop by itself)

Azure fleet data ──> Python: Random Forest, fuzzy health, expert system, K-Means ──> Streamlit dashboard

ESP32 windows ──every hour──> fan row (rpm, vibration, alarms as error codes)
                              └─> bridge model (trained on Azure, drift vs own normal) ──> P(failure < 24 h)
```

**One system, two levels.** The ESP32 (level 1) decides every second what is wrong and protects the
motor. Every hour its measurements become one row in the Azure format, and the fleet model (level 2),
trained on the 100 Azure machines, predicts whether a failure comes within 24 h and on which part
(`src/pdm/bridge.py`). It reads what carries over between machines: each sensor's drift from the
machine's own normal (z-score, the fan's normal is learnt in its first 48 h) and the recent errors.
Tested on simulated fan lives where the failure time is known: 12/12 failures caught, a median of 41 h
before, the right part 12/12, and 8 % of normal hours flagged (mild faults that never failed included).

## Repository layout

```
src/pdm/            Python package: data, features, split, models, evaluate, train, predict,
                    health (fuzzy), expert (forward chaining), monitor (joins the three),
                    fleet (fleet and machine views for the dashboard), rig_* (motor rig, ESP32 stream),
                    bridge (fan -> fleet), alerts (owner's Telegram through n8n)
params.yaml         every setting of the training pipeline
models/             trained model (model.joblib, not committed) and metrics.json
notebooks/          Colab notebooks: EDA + cleaning, models, fuzzy + expert, rig data
firmware/esp32_pdm/ ESP32 sketch + portable C core + Wokwi circuit (see its README)
dashboard/          Streamlit live dashboard
automation/         n8n workflow: alerts to the owner's Telegram (see its README)
data/               raw/ (public, not committed) and rig/ (our recordings)
docs/               wiring and report material
tests/              pytest suite, run by GitHub Actions
```

## Quick start

**Notebooks (Google Colab):** notebooks go in `notebooks/`; each will have an *Open in Colab* button.

**Local environment:**

```bash
git clone https://github.com/yassinebaoueb/motor-predictive-maintenance.git
cd motor-predictive-maintenance
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .
pytest -q
```

**Train the model (local):**

```bash
python -m pdm.train                     # download data, build features, train, evaluate, save
python -m pdm.train --rebuild-features  # recompute the feature table after changing features
```

Settings (split dates, model, hyperparameters) live in `params.yaml`. Results go to `models/metrics.json`.

**Health score and diagnosis:**

```bash
python -m pdm.monitor -n 3   # the 3 riskiest test hours: prediction, fuzzy health, speed, expert explanation
python -m pdm.analysis       # PCA: variance kept, what each component is, failure hours vs normal
python -m pdm.anomaly        # K-Means without labels: clusters found, failures caught vs Random Forest
python -m pdm.rig_models     # simulated motor rig: Decision Tree for the ESP32, Random Forest, K-Means
python -m pdm.export_c       # write the tree to firmware/esp32_pdm/model.h for the ESP32
python -m pdm.rig_stream monitor --port /dev/ttyUSB0   # real ESP32 (STREAM 1): see firmware/esp32_pdm/README.md
python -m pdm.rig_models --real data/rig/real          # retrain on windows recorded on the real motor
python -m pdm.bridge         # fan -> fleet: train on Azure with drift features, test on simulated fan lives
python -m pdm.bridge log --port /dev/ttyUSB0           # log the real fan, one row per hour
```

**Dashboard (Streamlit):**

```bash
streamlit run dashboard/app.py   # then open http://localhost:8501 in your browser
```

Needs a trained model (`python -m pdm.train`). It shows only the test period, hours the model never saw:

- **Live monitor:** replays one machine's real hourly readings (1 hour per tick, press Play), starting
  72 h before its riskiest hour. The gauge, the charts and the alert log update as the failure builds up.
  K-Means (fitted without labels) shows the current cluster and logs when the machine leaves the normal one.
- **Motor rig (ESP32):** the firmware's loop, simulated live once per second: pick a fault and its
  severity, press Play and watch the vibration and current signals, the spectrum with the bands that
  follow the speed, the tree's diagnosis, the fuzzy health and the motor being slowed down or stopped.
  RESET = maintenance done (the fault is fixed, the motor restarts). Source **ESP32**: the same page on
  the real motor, from the board's USB stream (firmware `STREAM 1`), with a PC re-check of every decision;
  source **Replay**: a session recorded with `python -m pdm.rig_stream record`.
- **Fan → fleet:** the bridge between the two levels: the fleet model's probability of a failure within
  24 h on a simulated 30-day fan life (failures marked, plus a mild fault that never failed), the drift it
  reads, and **Your fan**: the real fan's logged hours (saved while the Motor rig tab is connected to the
  ESP32) and its live prediction once its first 48 h have taught it what is normal.
- **Fleet:** every machine at the chosen hour, riskiest first, with health level, speed command,
  prediction, expert check and the ground truth (what really failed within 24 h).
- **Machine:** health gauge, speed, failure probability, sensor drift (z-scores), the actions and
  the rules that fired, and 7 days of failure probability and sensor history with the normal band.
- **Analytics:** validation and test scores, scores per class, confusion matrix, feature importance,
  a PCA section (scree plot, what each component is made of, failure hours vs normal hours) and a
  K-Means section (elbow, silhouette, the clusters found without labels, comparison with the Random Forest).

**Alerts** ([automation/README.md](automation/README.md)): the workers on site hear the ESP32's buzzer
and see its LEDs and press ACK to silence it; the owner, anywhere, gets a Telegram message on every status
change, when the floor acknowledges, and a reminder if nobody does within 2 min (PC → n8n → Telegram bot,
all free). The Motor rig tab shows the alerts sent and the buzzer state, with ACK and test buttons.

Use another settings file with `PDM_PARAMS=path/to/params.yaml streamlit run dashboard/app.py`.

## Hardware (about 70-90 TND, bought in Tunisia)

Optional: everything runs in the Wokwi simulator. For a real rig: ESP32 DevKit, MPU6050 (GY-521), ACS712 5A, L298N, 3-12 V DC motor (280), 12 V 2 A adapter, small propeller or disc, base plate. Wiring: [docs/wiring.md](docs/wiring.md). How to run the firmware: [firmware/esp32_pdm/README.md](firmware/esp32_pdm/README.md).

## Datasets

See [data/README.md](data/README.md).

## Limitations

- The public datasets are partly simulated; rig faults are induced on purpose (coin, loose screws, felt).
- A small motor does not wear out in two weeks, so time-to-failure is learned from the public data and shown on the rig as a health trend.
