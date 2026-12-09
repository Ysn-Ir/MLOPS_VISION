# GestureOps — Real-Time Hand Gesture Recognition & MLOps Platform

**GestureOps** is an end-to-end ML engineering system that combines **MediaPipe 3D hand landmark extraction**, a **PyTorch geometric MLP classifier**, **MLflow experiment tracking & model registry**, **DVC reproducible pipelines**, **FastAPI live studio & inference serving**, **Docker**, **GitHub Actions CI/CD**, and **drift monitoring**.

---

## 1. System Architecture

```mermaid
flowchart LR
    subgraph Vision["Computer Vision & Shared Preprocessing"]
        A["Webcam (OpenCV / DSHOW)"] --> B["MediaPipe HandLandmarker (21 x 3 = 63D)"]
        B --> C["normalize_landmarks() (Wrist Origin + Middle-MCP Scale)"]
    end

    subgraph MLOps["Automated MLOps Pipeline"]
        D["Raw CSV Sessions (data/raw/*.csv)"] --> E["validate.py (Schema & Quality)"]
        E --> F["preprocess.py (Session + Temporal Block Split)"]
        F --> G["train.py (EXP-001..004 + Geometric 98D MLP)"]
        G --> H["MLflow Tracking & Registry (champion)"]
        H --> I["Promotion Gate (best_model.pt)"]
    end

    subgraph Serving["FastAPI Studio & Monitoring"]
        C --> J["CameraStreamService (/video_feed + /collect/*)"]
        I -->|Hot-Reload| K["GestureInferenceService (/predict)"]
        K --> L["InferenceLogger (inference_log.csv)"]
        L --> M["Drift Monitor (/monitoring/drift)"]
    end
```

For a deep dive into every mathematical formula, architectural trade-off, and pipeline stage, see **[docs/architecture.md](docs/architecture.md)**.

---

## 2. Quick Start (One-Command Studio)

Start the unified FastAPI Studio server (which includes the live webcam stream, MediaPipe detection, sample collector, class manager, automated retraining, and drift monitoring):

```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser:
1. Select your camera index (`0` or `1`) and click **Start Camera**.
2. Hold gestures in front of the camera to see real-time predictions, confidence, smoothed consensus, and dispatched actions.
3. To add a **new gesture class**:
   - Enter the gesture name (e.g. `WAVE`) and action (e.g. `Greet`) → click **Add Class**.
   - Select the new class from the dropdown → click **Record** (`~100–200` varied frames) → click **Pause**.
   - Click **Run Automated Retrain** — FastAPI runs validation, splitting, `EXP-001`–`EXP-004`, MLflow registration, promotion gate, and hot-reloads the live model automatically.

### 2.1 One-command operations (`tasks.ps1`)

If you prefer the terminal, the same workflows are wrapped in a small PowerShell task runner:

```powershell
.\tasks.ps1 status      # probe the local API (:8000) and MLflow (:5000)
.\tasks.ps1 import      # import the HaGRID bootstrap dataset into data/raw
.\tasks.ps1 data        # validate + preprocess (session-aware split)
.\tasks.ps1 train       # train EXP-001..EXP-004 with MLflow tracking
.\tasks.ps1 pipeline    # reproducible DVC pipeline + dvc push
.\tasks.ps1 serve       # FastAPI Studio on http://127.0.0.1:8000
.\tasks.ps1 mlflow      # MLflow UI on http://127.0.0.1:5000
.\tasks.ps1 docker      # docker compose up --build
.\tasks.ps1 test        # full pytest suite
```

---

## 3. Configured Gesture Classes (12 Built-In + Dynamic Expansion)

| ID | Gesture | Action | HaGRID Source |
|---:|---|---|---|
| 0 | `OPEN_PALM` | Pause | `palm` |
| 1 | `FIST` | Stop | `fist` |
| 2 | `THUMBS_UP` | Confirm | `like` |
| 3 | `VICTORY` | Next | `peace` |
| 4 | `OK` | Select | `ok` |
| 5 | `POINTING` | Previous | `one` |
| 6 | `THUMBS_DOWN` | Reject | `dislike` |
| 7 | `CALL_ME` | Call | `call` |
| 8 | `ROCK` | Play | `rock` |
| 9 | `THREE` | Mode_3 | `three` |
| 10 | `FOUR` | Mode_4 | `four` |
| 11 | `MUTE` | Mute | `mute` |

---

## 4. Repository Layout

```text
mlops/
├── api/
│   ├── main.py              # FastAPI server, Studio UI, camera, collection & retrain endpoints
│   ├── schemas.py           # Pydantic v2 request/response contracts
│   └── static/index.html    # GestureOps Studio web dashboard
├── app/
│   └── main.py              # Optional standalone OpenCV desktop client
├── configs/
│   └── config.yaml          # Classes, action mappings, camera & serving settings
├── docs/
│   ├── architecture.md      # Thorough technical architecture & design guide
│   └── model_card.md        # Model details, evaluation, promotion policy & limitations
├── src/
│   ├── vision/              # camera.py, hand_detector.py, landmarks.py (shared normalizer)
│   ├── data/                # collect.py, import_hagrid.py, validate.py, preprocess.py
│   ├── models/              # classifier.py (98-D geometric MLP), train.py, evaluate.py
│   ├── pipelines/           # retrain.py (automated MLOps orchestrator + hot-reload)
│   ├── serving/             # inference.py, camera_service.py, smoothing.py
│   └── monitoring/          # monitor.py (InferenceLogger + drift summary + Evidently)
├── tests/                   # Pytest unit & integration suite
├── dvc.yaml                 # DVC reproducible pipeline stages
├── params.yaml              # Preprocessing & training hyperparameters
├── Dockerfile               # CPU inference container
├── docker-compose.yml       # FastAPI + MLflow server stack
├── tasks.ps1                # One-command operational task runner
└── .github/workflows/ci.yml # Automated tests & Docker build on push/PR
```

---

## 5. CLI Workflows (Optional)

```powershell
# Import public HaGRID landmarks (250 samples/class across 12 classes)
python -m src.data.import_hagrid --samples-per-class 250

# Collect additional personal webcam sessions
python -m src.data.collect --camera 0

# Run full automated retrain pipeline from CLI
python -m src.pipelines.retrain

# Launch MLflow UI to compare EXP-001..004 and inspect the 'champion' model
mlflow ui --backend-store-uri sqlite:///mlflow.db

# Run all unit and integration tests
python -m pytest -v

# Run containerized API + MLflow stack (full lifecycle: inference + retraining)
# Webcam streaming itself stays host-side; use the local uvicorn workflow for /video_feed.
docker compose up --build
```
