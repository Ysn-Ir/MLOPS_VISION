# GestureOps Architecture & Engineering Guide

This document explains **how GestureOps works internally**, **why each architectural decision was made**, and **how data, models, and live camera streams flow through the system**.

---

## 1. Separating Vision Extraction from Classification

Instead of feeding raw `640x480x3` RGB pixels into a Convolutional Neural Network (CNN), GestureOps splits perception into two stages:

1. **Pretrained Landmark Extractor (`src/vision/hand_detector.py`):**
   - Uses Google's MediaPipe Tasks `HandLandmarker` (`artifacts/hand_landmarker.task`) to detect a hand and return **21 anatomical 3D keypoints** (`(x, y, z)` for wrist, thumb, index, middle, ring, and pinky joints).
   - If no hand is present, it returns `HandDetectionResult(detected=False)` (`NO_HAND`), preventing the classifier from hallucinating gestures on empty frames.
2. **Custom PyTorch Classifier (`src/models/classifier.py`):**
   - Operates exclusively on the compact **63-dimensional** numerical landmark vector.
   - Trains on CPU in ~15 seconds, runs single-sample CPU inference in **< 1 ms**, and is completely decoupled from image backgrounds, skin tone, and camera resolution.

---

## 2. Shared Feature Normalization (`src/vision/landmarks.py`)

Raw MediaPipe coordinates depend on where the hand sits in the frame and how far it is from the lens. To make predictions invariant to position and distance, **`normalize_landmarks()`** is shared identically between offline preprocessing (`src/data/preprocess.py`), live API requests (`src/serving/inference.py`), and the webcam stream (`src/serving/camera_service.py`):

1. **Translation Normalization:** Subtract the wrist coordinate ($p_0$) from every landmark:
   $$p_i' = p_i - p_0 \quad (i = 0 \dots 20)$$
   The wrist becomes the origin `(0, 0, 0)`.
2. **Scale Normalization:** Divide by the Euclidean distance between the wrist ($0$) and middle-finger MCP joint ($9$), with a zero-division fallback (`eps = 1e-6`):
   $$p_i'' = \frac{p_i'}{\max(\|p_9 - p_0\|_2, \epsilon)}$$
3. **Why Rotation Normalization Is Disabled (`rotation_norm: false`):**
   Rotating every hand upright would erase the difference between `THUMBS_UP` and `THUMBS_DOWN`, or `VICTORY` and `ROCK` tilted sideways. Keeping orientation preserves directional gestures.

---

## 3. 98-D Geometric Feature Extraction & `GestureMLP`

In `src/models/classifier.py`, the public contract stays strictly **63 floats** (`x0..z20`), while `LandmarkFeatureExtractor` deterministically expands each `(batch, 63)` input inside `GestureMLP.forward()` into **98 features**:

| Feature Group | Count | Why It Helps |
|---|---:|---|
| Normalized `(x, y, z)` coords | 63 | Preserves 3D spatial orientation |
| Wrist-to-landmark L2 distances (`1..20`) | 20 | Explicitly encodes finger extension vs. curling |
| Palm-center-to-fingertip distances | 5 | Separates open palm, fist, and partial-finger counts (`THREE`, `FOUR`) |
| Pairwise fingertip distances | 10 | Explicitly captures pinch/touch gestures (`OK` where thumb tip `4` touches index tip `8`) |

Each hidden layer uses **`Linear -> LayerNorm -> ReLU -> Dropout`**:
- `LayerNorm` was chosen over `BatchNorm1d` so single-sample batches during training (`batch_size=1` tail batches) and CPU evaluation never fail or rely on running batch statistics.

---

## 4. Dataset Strategy & Anti-Leakage Splitting

### 4.1 Multi-Session + HaGRID Bootstrap (`src/data/import_hagrid.py`)
- `import_hagrid.py` reads Parquet footer metadata across the 26 shards of `Jayabalambika/hagrid-classification-512p-dataset` (~5 seconds), downloads only one pure row-group per target class, runs `HandDetector` locally, and writes balanced multi-session CSVs (`hagrid_001.csv` .. `hagrid_005.csv`) to `data/raw/`.
- Because raw CSVs store **un-normalized landmarks**, changing normalization logic later never requires re-recording data.

### 4.2 Session-Aware Splitting with New-Class Fallback (`src/data/preprocess.py`)
Consecutive webcam frames at 30 FPS are nearly identical. Splitting frames randomly causes severe **temporal data leakage**.
- **Multi-session classes (`>= 3` sessions):** `split_by_session()` uses `GroupShuffleSplit` on `session_id` so entire recording sessions are strictly isolated across `train`, `validation`, and `test`.
- **Newly added classes (`1` or `2` sessions):** When a user adds a brand-new class from the Studio UI and records a single session, pure `GroupShuffleSplit` would place that class in only one split (leaving `train` or `test` empty for that class). For those classes, `_split_temporal_blocks()` partitions each session into contiguous chronological blocks (`70%` train, `15%` val, `15%` test) so adjacent frames stay separated while guaranteeing the new class is both trained and evaluated.

---

## 5. Automated MLOps Pipeline & Hot-Reload (`src/pipelines/retrain.py`)

Triggering `POST /pipeline/retrain` (or clicking **Run Automated Retrain** in GestureOps Studio) runs `PipelineManager` in a background thread:

1. **Validate (`src/data/validate.py`):** Verifies schema (`63` finite floats, valid labels from `configs/config.yaml`, non-empty `session_id`) and ensures every configured class has recorded samples.
2. **Preprocess (`src/data/preprocess.py`):** Normalizes all samples via `normalize_landmarks()`, splits into `data/processed/{train,validation,test}.csv`, and saves `data/metadata/dataset_metadata.json`.
3. **Experiment Suite (`src/models/train.py`):** Trains `EXP-001` through `EXP-004` with deterministic seeds and early stopping, logging parameters, per-epoch curves, confusion matrices, and models to MLflow (`sqlite:///mlflow.db`).
4. **Promotion Gate:**
   - If `num_classes` is unchanged: promotes only if candidate macro F1 $\ge \text{champion F1} - 0.005$ and $\ge 0.70$.
   - If `num_classes` changed (new class added): promotes if candidate macro F1 $\ge 0.70$.
5. **Registry & Hot-Reload:** Registers the winning run under `GestureOpsClassifier` (`champion` alias) in MLflow, overwrites `artifacts/best_model.pt`, and atomically reloads `GestureInferenceService` under a `threading.RLock()` with zero server downtime.

---

## 6. Real-Time Smoothing, Action Dispatch & Thread Safety

- **Consensus Smoothing (`src/serving/smoothing.py`):** `PredictionSmoother` buffers predictions with `confidence >= 0.70` over a 5-frame window and emits a gesture only when majority consensus ($\ge 3/5$) is reached. On `NO_HAND`, the buffer resets immediately.
- **Debounced Actions:** `ActionDispatcher` enforces a `1.0s` cooldown for repeated identical actions while allowing immediate switches to different gestures.
- **Thread-Safe Concurrency:**
  - `GestureInferenceService` guards `load()` and `predict()` with `RLock` so hot-reloading a 13-class model never races with an in-flight 12-class request.
  - `InferenceLogger` guards CSV writes with a `threading.Lock()` and samples live camera frames (`1` in `10`) to prevent unbounded disk growth while monitoring drift.

---

## 7. FastAPI Endpoint Reference

| Method & Path | Purpose |
|---|---|
| `GET /` | GestureOps Studio web interface |
| `GET /health` | Liveness and model-loaded status |
| `POST /predict` | Classify a 63-D landmark vector |
| `GET /model/info` | Deployed model version, classes, and test metrics |
| `GET /metrics` | Request count, avg latency, per-class prediction counts |
| `GET /classes` / `POST /classes` | List configured gestures or register a new class dynamically |
| `GET /datasets/summary` | Per-class sample counts in `data/raw/` and missing-class alerts |
| `POST /camera/start` / `stop` / `GET /camera/status` | Control server webcam capture & switch camera index |
| `GET /video_feed` | Live MJPEG stream with landmark skeleton & HUD overlay |
| `POST /collect/start` / `stop` | Record labeled landmarks from the live stream |
| `POST /pipeline/retrain` / `GET /pipeline/status` | Trigger and monitor automated retraining |
| `POST /pipeline/retrain-if-drifted` | Trigger retraining automatically when drift or confidence thresholds fail |
| `GET /monitoring/drift` | Feature mean-shift & confidence drift summary |
| `POST /monitoring/report` / `GET /monitoring/report` | Generate and view the Evidently HTML `DataDriftPreset` report |

---

## 8. Deployment, Reproducibility & CI/CD

### 8.1 Docker Compose stack

`docker compose up --build` starts two services:

| Service | Image | Purpose |
|---|---|---|
| `api` | built from `Dockerfile` | FastAPI Studio, `/predict`, `/collect/*`, `/pipeline/*`, monitoring |
| `mlflow` | `ghcr.io/mlflow/mlflow:v3.18.0` | Tracking server + model registry with proxied artifacts |

The API image intentionally includes the **full lifecycle**, not just inference: PyTorch (CPU),
scikit-learn, MLflow, matplotlib, and Evidently. That means `POST /pipeline/retrain` can validate,
preprocess, train `EXP-001..004`, register the champion, and hot-reload **inside the container**.

Because data is versioned with DVC rather than Git, Compose mounts:

- `./data:/app/data` — raw session CSVs and processed splits (read/write for preprocessing)
- `./artifacts:/app/artifacts` — `best_model.pt`, inference logs, drift report (read/write)

`GESTUREOPS_TRACKING_URI=http://mlflow:5000` routes container retraining runs to the Compose MLflow
server. When the variable is unset (host CLI usage), it falls back to `sqlite:///mlflow.db`.

> Webcam access is host-only. The container serves `/predict`, retraining, and monitoring; use the
> local `uvicorn` workflow for `/video_feed` and `/collect/*` unless you pass a device into Docker.

### 8.2 DVC pipeline

`dvc.yaml` defines three stages with explicit dependencies and parameters:

```text
data/raw + validate.py            -> validate
data/raw + preprocess.py + params -> preprocess -> data/processed/*.csv + metadata
processed splits + train.py       -> train      -> artifacts/best_model.pt
```

`dvc repro` reruns only the stages whose dependencies or `params.yaml` values changed, and
`dvc push` publishes the versioned data to the configured remote.

### 8.3 CI/CD (`.github/workflows/ci.yml`)

Every push/PR to `main`/`master` runs two jobs:

1. **test** — installs the full requirements set on Ubuntu, then runs `pytest -v`.
2. **docker** — builds the production image and smoke-tests `from api.main import app`.

A newly trained model is never promoted implicitly: the promotion gate in `retrain.py` must pass
(macro-F1 within 0.005 of the champion, or ≥ 0.70 when the class set expands) before the checkpoint
and MLflow `champion` alias are updated.

### 8.4 Drift-triggered retraining

`POST /pipeline/retrain-if-drifted` bridges monitoring and automation:

1. Compare `artifacts/inference_log.csv` against `data/processed/train.csv`.
2. Compute mean shift per feature plus average confidence.
3. Trigger the retraining pipeline when `drifted_feature_count` or confidence crosses the configured thresholds.

This closes the loop: **collect → validate → train → evaluate → register → deploy → monitor → retrain**.

