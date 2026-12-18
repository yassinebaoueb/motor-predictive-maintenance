# Glossary

Every new term we meet while building the project, in plain words. Add to it as you learn.

| Term | Meaning |
| --- | --- |
| Repository (repo) | A project folder tracked by Git, with its full history of changes. |
| Commit | A saved snapshot of the project with a message saying what changed. |
| Virtual environment (venv) | A private Python installation for one project, so its libraries don't clash with other projects. |
| requirements.txt | The list of Python libraries the project needs; `pip install -r requirements.txt` installs them all. |
| CI (Continuous Integration) | A robot (GitHub Actions) that runs the tests on every push, so broken code is caught immediately. |
| Test (pytest) | A small piece of code that checks another piece of code gives the expected result. |
| Linter (ruff) | A tool that reads code and flags style problems and likely bugs without running it. 
| Smart App Control | A Windows security feature that blocks unsigned .exe files, such as pip.exe or pytest.exe from a venv. |
| python -m | Runs a tool through python.exe (python -m pip, python -m pytest), which avoids the Smart App Control block and always uses the active venv. |
| Wheel (.whl) | A pre-built package that pip installs directly; its name says which Python and OS it is for (cp314-win_amd64). |
| Branch | A parallel copy of the project where you work safely before merging into main. |
| Pull Request (PR) | A request to merge a branch into main, where CI runs and someone reviews the changes. |
| Interpreter | The Python program that runs your code; the editor must point to the one inside .venv.
| EDA (Exploratory Data Analysis) | Looking at the data with checks and plots before building any model, to understand it and find problems. |
| Feature | A column used as input to a model (volt, rotate, age...). |
| Sample (row, observation) | One line of a table; one measurement or one event. |
| Target (label) | The column the model must predict, e.g. failure or no failure. |
| Health check | First EDA step: shape, types, missing values, duplicates, date ranges. |
| Class imbalance | When one class is much rarer than the others (failures are <0.1% of hours), so accuracy becomes misleading. |
| Distribution | How the values of a column are spread: where they sit and how often each value appears. |
| Histogram | A bar plot that counts how many values fall in each interval (bin) of a numeric column. |
| Normal distribution | The symmetric bell-shaped distribution; most values near the mean, few far away. |
| Skewness | A measure of asymmetry: 0 = symmetric, >0 = longer right tail, <0 = longer left tail; within ±0.5 is roughly symmetric. |
| Quartile (Q1, Q3) | The values below which 25% (Q1) and 75% (Q3) of the data fall. |
| IQR (Interquartile range) | Q3 − Q1, the width of the middle 50% of the data. |
| Outlier | A value far from the rest; by the IQR rule, below Q1 − 1.5×IQR or above Q3 + 1.5×IQR. |
| Boxplot | A plot showing median, quartiles, whiskers and outliers of a numeric column. |
| Countplot | A bar chart of how many rows each category has. |
| Scaling | Putting features on similar ranges (e.g. StandardScaler) so big-valued features don't dominate distance-based models like KNN and K-Means. |
| Time series | Data indexed by time where the order matters (one reading per machine per hour). |
| Noise | Small random variation from one point to the next that carries no information. |
| Trend | A slower, lasting change in a signal (e.g. pressure rising over two days). |
| Rolling mean (moving average) | The mean of the last N points, recomputed at every step; smooths noise to show the trend. |
| DatetimeIndex | Using a datetime column as the row index so pandas can slice and plot by time. |
| Edge effect | Missing context for events near the start or end of the data (e.g. no history before the first failure). |
| Event window | A fixed slice of time around an event, e.g. the 48 h before each failure. |
| Aligning on the event | Measuring time relative to the event (hours before failure) so many events can be averaged together. |
| Baseline | The normal level of a signal, used as the reference to spot deviations. |
| z-score | (value − mean) / std: how many standard deviations a value is from normal; makes different units comparable. |
| Heatmap | A coloured table where the colour shows the size of each value. |
| Multi-class classification | Predicting one label among more than two classes (none, comp1, comp2, comp3, comp4). |
| Correlation (Pearson r) | A number from −1 to +1 measuring how much two numeric variables move together in a straight line; 0 = no linear link. |
| Correlation matrix | Table of the correlation of every pair of columns, often drawn as a heatmap. |
| Multicollinearity | Two or more features strongly correlated with each other, so they carry the same information. |
| Crosstab (contingency table) | Counts of every combination of two categorical variables. |
| Correlation ≠ causation | Two variables moving together does not prove that one causes the other. |
| Feature engineering | Building new input columns from raw data (rolling means, counts, time since an event) to help the model. |
| Rolling window feature | A statistic (mean, std, count) over the last N hours, computed per machine. |
| Rolling standard deviation | How unstable a signal was inside the window. |
| One-hot encoding | Turning a category into one 0/1 column per value (get_dummies). |
| Data leakage | Using information from the future in a feature, which makes test results look better than reality. |
| merge_asof | A nearest-in-time merge: for each row, the closest earlier or later event of the same key. |
| Label (target) | The value the model must predict; here the component that fails in the next 24 h, or none. |
| Prediction horizon | How far ahead the model predicts (24 h here). |
| Parquet | A compressed table file format that keeps column types; faster and smaller than CSV. |
| Train / test split | Learning on one part of the data and grading the model on another part it has never seen. |
| Time-based split | Training on the past and testing on the future; required for time series. |
| Gap | Rows dropped between train and test so that train labels do not look into the test period. |
| Baseline | The simplest possible model (e.g. always predict the most frequent class); any real model must beat it. |
| Decision Tree | A model that learns a sequence of yes/no questions on the features, choosing each question to make the groups as pure as possible. |
| max_depth | The maximum number of questions in a row in a tree; too deep leads to overfitting. |
| Overfitting | When a model memorises the training data and performs badly on new data. |
| class_weight="balanced" | Makes errors on rare classes cost more during training. |
| Precision | Of the alarms raised for a class, the share that were correct. |
| Recall | Of the real cases of a class, the share the model caught. |
| F1 score | The harmonic mean of precision and recall. |
| Macro F1 | The average F1 over all classes, each class counting equally. |
| Confusion matrix | Table of true class versus predicted class; the diagonal holds the correct answers. |
| Feature importance | How much each feature helped a tree make its decisions. |
| KNN (K-Nearest Neighbours) | Predicts the majority label of the K most similar training rows. |
| Logistic Regression | Weights each feature into a score per class and turns scores into probabilities; straight-line boundaries. |
| StandardScaler | Rescales each feature to mean 0 and standard deviation 1. |
| Pipeline | Chains preprocessing and model so preprocessing learns only from training data. |
| Undersampling | Keeping all rows of the rare classes and only a random sample of the frequent class. |
| Inference time | How long a trained model takes to make predictions. |
| Ensemble | A model made of many models whose predictions are combined. |
| Bagging | Training many models on random samples of the data and taking a vote (Random Forest). |
| Boosting | Training models one after another, each correcting the errors of the previous ones (gradient boosting). |
| Validation set | Data used to compare and tune models; never used for the final score. |
| Hyperparameter | A setting chosen before training (e.g. max_depth), not learned by the model. |
| Grid search | Trying every combination of hyperparameter values and keeping the best one. |
| min_samples_leaf | Smallest number of rows allowed in a final leaf of a tree. |
| n_estimators | Number of trees in a forest or boosting model. |
| Learning rate | How much each new boosting tree corrects the previous ones. |
| Module | A .py file whose functions can be imported elsewhere (from pdm.features import build_features). |
| Package | A folder of modules with an __init__.py (src/pdm/), installed with pip install -e . |
| Unit test | A small test that runs one function on tiny fake data and checks the answer with assert. |
| End-to-end test | A test that runs the whole pipeline (data to saved model) on a small fake dataset. |
| Pipeline (training) | The fixed chain of steps raw data, features, split, train, evaluate, save, run with one command. |
| Configuration file (params.yaml) | A file holding every setting, so a run can be changed and reproduced without editing code. |
| Model registry | A dictionary from a model name to the code that builds it, so the model is chosen in the config. |
| Serialization (joblib) | Saving a trained Python object to a file so another program can load and use it. |
| CLI (command-line interface) | Running a program from the terminal with options, like python -m pdm.train --rebuild-features. |
| Caching | Saving a slow intermediate result (the feature table) to reuse it instead of recomputing. |
| Fuzzy logic | Logic where a statement can be partly true (a degree between 0 and 1), e.g. "vibration is 0.7 high". |
| Membership function | Curve giving how much a value belongs to a fuzzy set (low, medium, high). |
| Mamdani inference | Fuzzy method: fuzzify inputs, apply IF-THEN rules, combine the outputs, then defuzzify into one number. |
| Defuzzification (centroid) | Turning the combined fuzzy output into one crisp number by taking its centre of gravity. |
| Health score | 0-100 % summary of the motor's condition, computed by the fuzzy system. |
| Expert system | Program that reasons with IF-THEN rules written from expert knowledge and explains its conclusions. |
| Knowledge base | The set of rules of an expert system. |
| Fact | A piece of known information the rules work on, e.g. "pressure_high". |
| Forward chaining | Start from the known facts, fire every rule whose conditions hold, repeat until nothing new is found. |
| z-score | How many standard deviations a value is from the normal mean; above 1 means clearly unusual. |
| predict_proba | The probability the model gives to each class, not only the winning class. |
| Dashboard | A page that shows the state of the system at a glance, here the health of every machine. |
| Streamlit | Python library that turns a script into a web app; the page reruns the script on every click. |
| st.cache_data / st.cache_resource | Streamlit caching: load the data and the model once, reuse them on every rerun. |
| Gauge | Dial chart showing one value on a scale with coloured zones (here health: critical, warning, healthy). |
| Ground truth | What really happened (the real failures), used to check the model's predictions. |
| Replay | Playing recorded data back in order, hour by hour, as if it were arriving live. |
| Fragment (st.fragment) | Part of a Streamlit page that reruns on its own timer without reloading the whole page. |
| Confusion matrix | Table of true class (rows) against predicted class (columns); the diagonal holds the correct predictions. |
| PCA (principal component analysis) | Finds new axes, mixes of the original features, ordered by how much of the data's spread they keep. |
| Explained variance | Share of the data's total spread kept by one principal component. |
| Scree plot | Bar chart of the explained variance per component, used to choose how many components to keep. |
| Loading | Weight of one original feature in one principal component; large weights tell what the component means. |
| K-Means | Unsupervised algorithm that splits the data into k groups (clusters) around k centres, without labels. |
| Centroid | Centre of a cluster: the mean of all the points assigned to it. |
| Inertia | Sum of squared distances from each point to its centroid; always drops when k grows. |
| Elbow method | Choose k where the inertia stops dropping fast (the bend of the curve). |
| Silhouette score | From -1 to 1: how close a point is to its own cluster compared with the nearest other one. |
| Anomaly detection | Flagging data that does not look like normal behaviour, here hours outside the normal cluster. |
| Lead time (warning time) | Hours between the first alarm and the real failure. |
| Sampling rate | How many measurements per second a sensor takes (here 1,024 Hz). |
| Window | A fixed slice of signal (here 1 s = 1,024 samples) on which features are computed. |
| RMS (root mean square) | The "energy" level of a signal: square root of the mean of the squared values. |
| Crest factor | Peak divided by RMS; high when the signal has sharp shocks. |
| Kurtosis | How spiky a signal is: 1.5 for a pure sine, 3 for random noise, higher with impacts. |
| FFT (fast Fourier transform) | Turns a signal into its frequencies: how much of each frequency it contains. |
| Frequency band | A range of frequencies (e.g. 15-35 Hz) whose energy is used as one feature. |
| 1x, 2x (orders) | Multiples of the running speed: 1x = once per revolution, 2x = twice per revolution. |
| Imbalance / misalignment / looseness | Classic motor faults that raise 1x, 2x, and many harmonics respectively. |
| Adjusted Rand index | Agreement between two groupings, 1 = identical, 0 = no better than random. |
| Edge AI | Running the model on the device itself (here the ESP32), with no PC or internet. |
| ESP32 | Low-cost microcontroller with Wi-Fi, 520 KB of RAM and a floating-point unit. |
| Wokwi | Online simulator for Arduino/ESP32 circuits: runs the real firmware without hardware. |
| PWM (pulse-width modulation) | Switching a supply on and off fast; the on-time share (duty cycle) sets the motor speed. |
| Firmware | The program that runs on a microcontroller. |
| Code generation (model export) | Turning a trained model into source code, here the tree into C if/else. |
| Closed loop | The output (speed command) changes what is measured next (vibration), which changes the output. |
| Latch | A state that stays on until someone resets it, like the motor stop. |
| Order tracking | Measuring vibration in multiples of the running speed (orders) instead of fixed Hz, so bands follow the motor when it slows down. |
| Commutator ripple | Small current pulses of a brushed DC motor, one per commutator segment: their frequency gives the speed without a sensor. |
| Hysteresis (hold time) | Waiting before reversing a decision, to avoid switching back and forth. |
| Data stream | Data sent continuously as it is produced, here one line per 1 s window from the ESP32 to the PC. |
| Serial port (UART over USB) | The ESP32's link to the PC through its USB cable; the speed is in baud (bits per second). |
| Base64 | A way to write binary data (the int16 samples) as plain text so it fits in a text line. |
| Calibration | Measuring a sensor's offset or a motor's constant (current zero, ripples per turn) once, before use. |
| Aliasing | A frequency above half the sampling rate shows up as a false lower frequency; a low-pass filter prevents it. |
| Domain shift (sim-to-real gap) | A model trained on simulated data meets real data that looks different, so it must be retrained or adapted. |
| Edge vs fleet level | Edge: decisions on the device every second (protect the motor). Fleet: hourly data from many machines, to plan maintenance. |
| Transfer (machine-independent features) | Training on some machines and using the model on another: it works when the inputs mean the same thing on both, like a drift from each machine's own normal. |
| Commissioning period | The first hours of a new machine, used to learn its own normal before judging it. |
| Lead time | How long before a failure the first warning comes. |
| Webhook | A URL that receives data pushed to it (here the PC posts each alert to n8n). |
| Workflow automation (n8n) | Connecting services with a visual chain of steps (receive alert → format → send Telegram), no server code. |
| Alert fatigue | Too many alerts make people ignore them, so only status changes are sent, with a cooldown. |
| Passive buzzer | A small speaker that sounds at the frequency the microcontroller plays (tone()). |
| Acknowledgement (ACK) | A worker confirms they saw an alarm: it goes quiet, and the owner knows someone is on it. |
| Escalation | If nobody acknowledges a critical alarm in time (2 min), a reminder goes to the next person up. |
