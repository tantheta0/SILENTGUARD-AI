# SILENTGUARD AI
### Bearing Fault Detection and Diagnosis from Vibration Signals (Mini Project)

SILENTGUARD AI is a Python-based predictive maintenance mini project. It takes raw vibration signals from industrial bearings, extracts time-domain and frequency-domain features, and uses machine learning to (1) detect abnormal behavior and (2) classify the type of bearing fault.

---

## Problem Statement

Bearings are among the most common failure points in rotating machinery. Failures found late cause unplanned downtime and repair cost. Vibration signals change measurably when a bearing develops a fault, so they can be used to detect problems earlier than manual inspection.

This project builds a pipeline that turns raw vibration data into a fault prediction, and evaluates it honestly on data it has not seen.

## Objectives

1. Extract meaningful features from raw vibration signals (time domain and FFT-based frequency domain).
2. Train classifiers to identify bearing condition: Normal, Inner Race fault, Ball fault, Outer Race fault.
3. Build an anomaly detector trained on healthy data only, to flag abnormal behavior without needing labelled faults.
4. Compare classical models and report results with a leakage-free evaluation.
5. Design the code around dataset adapters, so new datasets can be added without rewriting the pipeline, and validate this with a second dataset (Paderborn).
6. Serve the trained models through a FastAPI backend and provide a Streamlit front end where a signal can be uploaded and the prediction is displayed.

## Dataset

**CWRU Bearing Data Center** (Case Western Reserve University), a standard public benchmark for bearing fault diagnosis. It contains drive-end and fan-end vibration recordings for healthy bearings and bearings with seeded faults of different types and sizes, recorded under different motor loads.

**Paderborn University Bearing Dataset** is used as the second dataset. It covers the same task (bearing condition from vibration) but has a higher sampling rate, different test rig and includes both artificially damaged and real run-to-failure damaged bearings. This makes it a useful check that the pipeline is not tied to CWRU.

Download instructions are in `datasets/README.md`. Raw data files are not committed to the repository.

### Why not every dataset?

Not all benchmark datasets pose the same problem, so a single model cannot simply be pointed at all of them:

| Dataset | Data type | Task | Fits this pipeline? |
|---|---|---|---|
| CWRU | Vibration | Fault classification | Yes (primary) |
| Paderborn | Vibration (and motor current) | Fault classification | Yes (second dataset) |
| MIMII | Audio (.wav) | Anomaly detection | Partly: needs audio features such as log-mel spectrograms |
| NASA C-MAPSS | Multivariate sensor time series | RUL regression | No: needs a separate regression pipeline |

MIMII and C-MAPSS are listed as future work. Each dataset is trained and evaluated separately within its own domain.

## Methodology

```
Raw vibration signal
        |
        v
Segmentation into fixed-length windows
        |
        v
Feature extraction
  - Time domain: RMS, peak-to-peak, skewness, kurtosis, crest factor
  - Frequency domain: FFT band energies, spectral centroid, dominant frequency
        |
        v
Fault classification (Random Forest, XGBoost, SVM)
        +
Anomaly detection (Isolation Forest, trained on Normal only)
        |
        v
Evaluation
        |
        v
FastAPI backend (serves trained models)
        |
        v
Streamlit front end (upload, plots, prediction)
```

### Backend API

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Takes a dataset name and a signal window; returns fault class, class probabilities and anomaly score |
| `GET /health` | Confirms the service is running and models are loaded |
| `GET /model-info` | Returns model names, features used and evaluation metrics |

Models are saved with `joblib` after training and loaded once at server startup. Request bodies are validated with Pydantic (for example, signal window length) so malformed input returns a clear error instead of crashing feature extraction.

### Multi-dataset design

Each dataset gets its own adapter in `src/datasets/` that converts raw files into one common format: signal windows, labels, sampling rate and recording ID. Everything after the adapter (feature extraction, models, evaluation) works on that common format.

- Feature functions take the sampling rate as an argument, so frequency features are computed correctly at 12 kHz, 48 kHz or 64 kHz.
- Window length is defined in seconds, not samples, so it means the same thing across datasets.
- Label names are mapped to a shared scheme (Normal, Inner Race, Outer Race, Ball) where the datasets allow it; classes that do not exist in both are reported separately.
- Adding a dataset means writing one adapter file and registering it, nothing else.

### Evaluation plan (avoiding data leakage)

Windows cut from the same recording are highly similar. If they are split randomly into train and test sets, the test score is inflated. This project therefore:

- splits train and test **by recording file**, not by window;
- additionally tests **cross-load generalization** (train on some motor loads, test on a held-out load);
- reports accuracy, per-class precision/recall/F1 and a confusion matrix;
- trains and tests each dataset separately first, then reports a **cross-dataset** experiment (train on CWRU, test on Paderborn) and discusses the drop in performance caused by the change in rig, sampling rate and damage type;
- for anomaly detection, reports ROC-AUC and the false alarm rate on healthy data.

## Technology Stack

| Purpose | Tools |
|---|---|
| Language | Python 3 |
| Data handling and signal processing | NumPy, Pandas, SciPy |
| Machine learning | scikit-learn, XGBoost |
| Visualization | Matplotlib (analysis), Plotly (front end) |
| Backend API | FastAPI, Uvicorn, Pydantic, joblib |
| Front end | Streamlit, Plotly |
| Version control | Git, GitHub |

## Project Structure

```
silentguard-ai/
├── datasets/        # Dataset download instructions (data not committed)
├── src/
│   ├── datasets/
│   │   ├── base.py        # Common adapter interface and output format
│   │   ├── cwru.py        # CWRU adapter
│   │   └── paderborn.py   # Paderborn adapter
│   ├── features.py        # Time and frequency feature extraction
│   ├── train.py           # Classifier training
│   ├── anomaly.py         # Isolation Forest anomaly detector
│   └── evaluate.py        # Metrics, confusion matrix, plots
├── notebooks/       # Exploration and result plots
├── backend/
│   ├── main.py            # FastAPI app and endpoints
│   └── schemas.py         # Pydantic request/response models
├── frontend/
│   └── app.py             # Streamlit interface
├── models/          # Saved trained models (joblib)
├── results/         # Saved metrics and figures
├── tests/           # Unit tests for feature functions
├── requirements.txt
└── README.md
```

## Project Plan (8 weeks)

| Week | Goal |
|---|---|
| 1 | Literature review, download CWRU, explore signals |
| 2 | Adapter interface, CWRU adapter and windowing |
| 3 | Feature extraction and visualization |
| 4 | Train and tune classifiers |
| 5 | Leakage-free and cross-load evaluation |
| 6 | Anomaly detection, Paderborn adapter and cross-dataset experiment |
| 7 | FastAPI backend (save models, `/predict`, `/health`, `/model-info`) |
| 8 | Streamlit front end, final report, presentation, cleanup |

## Current Status

- [ ] Dataset adapter interface and CWRU adapter
- [ ] Feature extraction
- [ ] Fault classification
- [ ] Leakage-free evaluation
- [ ] Anomaly detection
- [ ] Paderborn adapter and cross-dataset experiment
- [ ] FastAPI backend
- [ ] Streamlit front end
- [ ] Final report

Results will be added to this README only after they have been produced and verified.

## Future Work

These are outside the scope of the mini project and are listed only as possible extensions:

- Wavelet and STFT-based features
- Deep learning models (CNN, autoencoder)
- SHAP-based explainability
- Remaining Useful Life estimation on NASA C-MAPSS (separate regression pipeline)
- MIMII audio dataset (anomaly detection with audio features)
- Digital twin and a React-based monitoring dashboard

## Limitations

- CWRU is a laboratory dataset with artificially seeded faults. Real plant data is noisier and conditions vary more, so results here will not transfer directly to industry.
- Cross-dataset performance is expected to drop because of differences in rigs, sampling rates and fault types; this is reported, not hidden.
- Results cover only the fault types, sizes and loads present in the dataset.

## References

- Case Western Reserve University Bearing Data Center (dataset).
- Add the papers you read during the literature review here.

## Disclaimer

This is an academic prototype. Its predictions are not certified industrial safety assessments and must not be used as the sole basis for maintenance decisions.

## Author

Developed as a mini project by a 3rd-year B.Tech Computer Science student.
