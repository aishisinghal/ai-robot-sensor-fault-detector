# AI Robot Sensor Fault Detector

An educational predictive-maintenance prototype that explores real bearing vibration recordings and flags windows that differ from a healthy reference using scikit-learn Isolation Forest.

> This is a learning and portfolio project, not a certified industrial safety system or a physical fault diagnosis tool.

## Why sensor anomaly detection matters in robotics

Robot joints, motors, and bearings produce vibration while operating. A change in vibration can provide an early maintenance clue. An anomaly detector can help prioritize inspection, but a signal change can also come from speed, load, mounting, or sensor differences.

## Dataset

This project uses a manageable subset of the [Case Western Reserve University (CWRU) Bearing Data Center](https://engineering.case.edu/bearingdatacenter), an experimental motor bearing test-rig dataset. Its documentation describes healthy baseline and seeded single-point bearing faults, with load, approximate speed, fault location, and fault diameter. The original files are MATLAB `.mat` recordings; this application analyzes the drive-end accelerometer (`DE`) time channel at 12 kHz. Other data channels include fan-end (`FE`) and base (`BA`) vibration and motor speed (`RPM`).

The chosen five recordings (97, 98, 105, 118, 130) are described in [data/README.md](data/README.md). The CWRU pages do not present a clear general-purpose redistribution license. Cite CWRU and consult its current terms before redistributing raw data. Raw data is not included here.

## Method

1. Read and validate each `.mat` recording.
2. Divide the drive-end signal into non-overlapping 2048-sample windows (about 0.171 seconds at 12 kHz).
3. Calculate time-domain statistics and two FFT features.
4. Fit Isolation Forest using healthy recording 97 only.
5. Score other complete recordings, including held-out healthy and labelled fault examples.

Features include mean (signed average), standard deviation (spread), RMS (typical magnitude), min/max and peak-to-peak (range), energy (sum of squared samples), skewness (distribution asymmetry), kurtosis (spike/heavy-tail tendency), dominant frequency (strongest nonzero FFT component), and spectral centroid (magnitude-weighted frequency center). The Fast Fourier Transform (FFT) rewrites a short signal as a mixture of frequencies, making repeating vibration patterns easier to inspect.

Isolation Forest builds randomized feature splits. Unusual windows tend to be separated by fewer splits. Its score ranks unusualness relative to this fit; it does not identify a physical cause. The `contamination=0.05` setting is a model threshold choice and is not a claimed real fault rate.

## Leakage-aware evaluation

The training recording is 97.mat. Evaluation uses separate recording files (98, 105, 118, 130). The split occurs by recording before scoring, so windows from the same recording do not appear in both fit and evaluation. This avoids the misleadingly easy result that can come from randomly splitting highly related windows. The labelled held-out recordings support precision, recall, F1, and a confusion matrix. Window-level metrics are descriptive because neighboring windows are correlated. There is only one held-out healthy load and a small set of seeded faults; this does not demonstrate generalization to new machines or all operating conditions.

The dashboard also explains false positives (healthy windows flagged) and false negatives (fault-labelled windows missed). Accuracy alone can hide missed faults when normal examples dominate, so precision, recall, and F1 are more informative.

## Project structure

```text
app.py
train.py
requirements.txt
data/README.md
data/raw/cwru/       # downloaded .mat files, not committed
models/              # trained model and evaluation outputs
src/data_loader.py
src/feature_extraction.py
src/anomaly_detection.py
src/evaluation.py
```

## Install

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Prepare the dataset

Follow [data/README.md](data/README.md) to download the five original files and place them in `data/raw/cwru/` with numeric names. You should see `97.mat`, `98.mat`, `105.mat`, `118.mat`, and `130.mat`. If the source site changes, use its Data Files pages and preserve these original record IDs. The application gives a clear message if files are missing or malformed.

## Train and evaluate

From this project directory:

```bash
python train.py
```

This writes `models/isolation_forest.joblib`, `models/evaluation_windows.csv`, and `models/metrics.json`. Metrics are calculated from your downloaded data, not embedded in the code.

## Launch dashboard

```bash
streamlit run app.py
```

Use the sidebar to explore recordings, inspect a time signal and FFT spectrum, score windows, and review evaluation metrics. Training is reproducibly repeated in the dashboard from recording 97.

## Verify it works

With dependencies installed and all five data files in place, `python train.py` should report training recording 97, held-out evaluation recordings, and calculated precision/recall/F1. Then launch Streamlit and confirm the Dataset Explorer lists five recordings, Signal Visualisation plots the selected signal, and Model Evaluation displays a confusion matrix. The results may vary if you change files, windowing, or model settings; no performance is promised.

## Screenshots

Add screenshots of the dashboard here after running it locally.

## Limitations

- The CWRU test rig and seeded faults are not a substitute for representative robot field data.
- The sample subset is small and mostly uses one operating load for fault cases.
- Threshold and performance depend on feature choice, data selection, sensor installation, and load/speed.
- A flagged window means unusual relative to the training examples; it does not diagnose a bearing component.
- The model is not safety-certified and should not control or protect equipment.
- Dataset access/redistribution rights should be checked with the original provider; this repository does not bundle raw recordings.

## Future improvements

- Add more independent recordings and test a held-out operating condition deliberately.
- Compare the simple RMS threshold baseline against Isolation Forest on the same held-out recordings.
- Add an expert-reviewed threshold selection workflow and uncertainty discussion.
- Validate on data from a different machine before making any generalization claim.
- Add sensor calibration and unit metadata when available.

## Beginner learning guide

1. **Anomaly detection:** finding observations that differ from a reference pattern, often without examples of every fault.
2. **Why Isolation Forest:** it can fit healthy feature examples without fault labels and gives a simple unusualness score.
3. **Vibration signals:** an accelerometer measures motion; repeated rotation and impacts create changing amplitudes over time.
4. **Features:** statistics compress a window into readable summaries, while FFT features summarize frequency content.
5. **Learning normal:** the model sees feature vectors only from recording 97 and builds random splits that isolate points.
6. **Scores:** higher displayed scores mean more unusual under the fitted model. They are not probabilities of failure.
7. **Evaluation:** precision, recall, F1, and a confusion matrix compare flags with the dataset's normal/fault labels.
8. **Data leakage:** if windows from one recording are split between training and testing, near-duplicates can make test results look too good. This project holds out entire recordings.
9. **Limitations:** small controlled dataset, seeded faults, restricted operating conditions, and no causal diagnosis.
10. **Interview questions to prepare for:** Why use anomaly detection instead of classification? How did you prevent recording leakage? What does contamination mean? Why are recall and precision both useful? What happens if load changes? How would you validate on a robot? Why is an anomaly not the same as a confirmed fault?
