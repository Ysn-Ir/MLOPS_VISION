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
        H --> I["Selection Policy + Promotion Gate (best_model.pt)"]
    end

    subgraph Serving["FastAPI Studio & Monitoring"]
        C --> J["CameraStreamService (/video_feed + /collect/*)"]
        I -->|Hot-Reload| K["GestureInferenceService (/predict)"]
        K --> L["InferenceLogger (inference_log.csv)"]
        L --> M["Drift Monitor (/monitoring/drift + scheduler)"]
        K --> N["Prometheus (/metrics/prometheus)"]
        M --> N
        N --> O["Prometheus + Alert Rules + Grafana"]
        M -->|Threshold breached| P["Auto-retrain (cooldown + toggle)"]
        P --> G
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
4. In **Champion & Experiment Selection**, compare the locally trained runs and click **Promote** to serve a different checkpoint.
5. In **Serving & Drift Telemetry**, toggle **Scheduled auto-retrain** and watch the scheduler status, or open Prometheus/Grafana from the header.

### 2.1 One-command operations (`tasks.ps1`)

If you prefer the terminal, the same workflows are wrapped in a small PowerShell task runner:

```powershell
.\tasks.ps1 status      # probe the local API (:8000) and MLflow (:5000)
.\tasks.ps1 bootstrap   # fresh checkout: HaGRID import -> DVC repro -> DVC push
.\tasks.ps1 import      # import the HaGRID bootstrap dataset into data/raw
.\tasks.ps1 data        # validate + preprocess (session-aware split)
.\tasks.ps1 train       # train EXP-001..EXP-004 with MLflow tracking
.\tasks.ps1 pipeline    # reproducible DVC pipeline + dvc push
.\tasks.ps1 pull        # restore DVC-tracked data/model from the remote
.\tasks.ps1 push        # publish DVC-tracked data/model to the remote
.\tasks.ps1 monitor     # scheduled drift monitor (auto-retrain enabled)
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
│   ├── pipelines/           # retrain.py (orchestrator), promote.py (manual champion promotion)
│   ├── serving/             # inference.py, camera_service.py, smoothing.py
│   └── monitoring/          # monitor.py, metrics.py (Prometheus), scheduler.py (drift + auto-retrain)
├── monitoring/              # Prometheus scrape/alert config + Grafana provisioning & dashboard
├── scripts/                 # CI smoke-test helpers (checkpoint + container HTTP checks)
├── tests/                   # Pytest unit & integration suite
├── constraints.txt          # Exact tested dependency versions for reproducible installs
├── dvc.yaml                 # DVC reproducible pipeline stages
├── params.yaml              # Preprocessing, training & model-selection policy
├── Dockerfile               # CPU inference + retraining container
├── docker-compose.yml       # FastAPI + MLflow + Prometheus + Grafana stack
├── tasks.ps1                # One-command operational task runner
└── .github/workflows/       # ci.yml (test/docker smoke) + publish.yml (GHCR)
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

# Run the scheduled drift monitor without the API (single check)
python -m src.monitoring.scheduler --once
```

---

## 6. Monitoring, Alerts & Automated Retraining

`docker compose up --build` also starts a monitoring stack:

| Service | URL | Purpose |
|---|---|---|
| API | http://127.0.0.1:8000 | Studio, `/predict`, `/metrics/prometheus` |
| MLflow | http://127.0.0.1:5000 | Experiment tracking & model registry |
| Prometheus | http://127.0.0.1:9090 | Scrapes `api:8000/metrics/prometheus` every 15 s |
| Grafana | http://127.0.0.1:3000 | Pre-provisioned **GestureOps Serving & MLOps** dashboard (`admin` / `admin`) |

**Prometheus metrics** (`src/monitoring/metrics.py`): prediction counters and latency histogram,
model-loaded/model-info gauges, promotion counter, drifted-feature and mean-shift gauges, average
confidence, drift-check counters, retrain run counters, and in-progress retrain gauge.

**Alert rules** (`monitoring/alert_rules.yml`) cover API down, model not loaded, p95 latency, rising
inference errors, feature drift, low confidence, failed retraining, and stuck retraining.

**Scheduler** (`src/monitoring/scheduler.py`) runs inside the API lifespan (and as a CLI) when enabled.
It compares `artifacts/inference_log.csv` against `data/processed/train.csv`, records metrics, and
optionally triggers `PipelineManager` when drift or confidence thresholds are exceeded, guarded by a
cooldown and by the pipeline's current state.

| Environment variable | Default | Meaning |
|---|---|---|
| `GESTUREOPS_DRIFT_INTERVAL_SECONDS` | `0` (off locally, `60` in Compose) | Scheduler interval |
| `GESTUREOPS_AUTO_RETRAIN` | `false` (`true` in Compose) | Retrain automatically on unhealthy drift |
| `GESTUREOPS_MAX_DRIFTED_FEATURES` | `5` | Drift threshold |
| `GESTUREOPS_MIN_AVG_CONFIDENCE` | `0.70` | Confidence threshold |
| `GESTUREOPS_RETRAIN_COOLDOWN_SECONDS` | `3600` | Minimum time between automatic retrains |

Runtime controls: `GET /monitoring/status`, `POST /monitoring/auto-retrain?enabled=true|false`,
`GET /monitoring/drift`, and `POST /monitoring/report`.

---

## 7. Model Selection & Champion Promotion

`params.yaml` defines the selection policy used by both `dvc repro` and retraining:

```yaml
training:
  selection:
    primary_metric: f1_macro
    tie_breaker: accuracy
    latency_penalty: 0.0   # score = primary + 1e-4 * tie_breaker - penalty * latency_ms
```

`GET /experiments` reads `artifacts/EXP-00X.pt`, ranks runs by that policy, and marks the champion.
`POST /pipeline/promote/{run_name}` atomically copies a chosen checkpoint to `artifacts/best_model.pt`,
updates the MLflow `champion` alias when available, hot-reloads the API, and refreshes metrics. The
Studio exposes the same leaderboard with a **Promote** button. Automatic retraining still uses the
macro-F1 promotion gate, so manual promotion is the only way to override it.

---

## 8. Reproducibility, DVC & Dependency Pinning

- `constraints.txt` pins every tested dependency version; CI and `tasks.ps1 install` use
  `pip install -r requirements.txt -c constraints.txt`, then `pip check`.
- DVC tracks `data/raw`, the processed splits, and `artifacts/best_model.pt`. The default remote is the
  gitignored `.dvc_storage/` folder at the repo root, which keeps data/model publishing off the Git history.
- To use a shared folder or another machine, point DVC at it before pulling/pushing:

```powershell
$env:GESTUREOPS_DVC_REMOTE = "D:\shared\gestureops-dvc"
.\tasks.ps1 pipeline      # configures the remote, dvc repro, dvc push
.\tasks.ps1 pull          # on another machine: restores data + champion checkpoint
```

A fresh clone without the remote can still rebuild everything from `data/raw` with
`.\tasks.ps1 bootstrap` (requires the HaGRID import to succeed).

---

## 9. CI/CD & Container Publishing

- **CI** (`.github/workflows/ci.yml`):
  - `test`: installs CPU PyTorch + pinned requirements, runs `pytest -v`.
  - `security`: non-blocking `pip-audit` dependency scan.
  - `docker`: builds the image, generates a deterministic smoke checkpoint **inside the image**, starts
    the container, and asserts `/health`, `/model/info`, `/predict`, and `/metrics/prometheus`.
- **Publish** (`.github/workflows/publish.yml`): builds and pushes multi-tag images to
  `ghcr.io/<owner>/<repo>` on `main`, version tags, and manual dispatch, with SBOM/provenance and a
  Trivy scan uploaded to GitHub code scanning. No external cloud credentials are required —
  `GITHUB_TOKEN` is sufficient.
- **Dependabot** (`.github/dependabot.yml`) opens weekly grouped PRs for pip, GitHub Actions, and Docker.

```powershell
# After the publish workflow succeeds, pull the published image
docker pull ghcr.io/ysn-ir/mlops_vision:latest
```
