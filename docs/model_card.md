# GestureOps Model Card

## Model details

| Field | Value |
|---|---|
| Name | `GestureOpsClassifier` |
| Registry / alias | MLflow Model Registry, alias `champion` |
| Version | v1 / v2 (see `mlflow.db`) |
| Task | Static hand-gesture classification from MediaPipe landmarks |
| Framework | PyTorch 2.x (CPU) |
| Artifact | `artifacts/best_model.pt` |
| Input | 63 raw MediaPipe landmarks (`x0..z20`), normalized at serving time |
| Internal features | 98 geometric features (63 coords + distances) via `LandmarkFeatureExtractor` + `LayerNorm` |
| Output | 12 class logits -> Softmax probabilities |
| Architecture | MLP `98 -> 256 -> 128 -> 12`, ReLU + Dropout(0.25) |
| Inference latency | ~0.55 ms per sample on CPU |
| Trained | Session-aware split of 8,008 raw samples across 6 sessions |

## Intended use

- Real-time desktop/webcam gesture control (pause, stop, confirm, next, select, previous).
- Research/teaching prototype for end-to-end MLOps on tabular landmark features.
- Not intended for safety-critical or biometric identification use.

## Classes

`OPEN_PALM`, `FIST`, `THUMBS_UP`, `VICTORY`, `OK`, `POINTING`,
`THUMBS_DOWN`, `CALL_ME`, `ROCK`, `THREE`, `FOUR`, `MUTE`.
`NO_HAND` is handled by the detection pipeline, not by this classifier.

## Training data

- Bootstrap: 3,000 real HaGRID samples (250/class across 12 gestures), imported with `src/data/import_hagrid.py`.
- Custom webcam sessions: `data/raw/session_*.csv` recorded through `/collect/*`.
- Raw landmark vectors are preserved; normalization is re-applied at train and serve time by the shared `normalize_landmarks()` function.

## Evaluation

- Held-out test split isolated by `session_id` (no adjacent frames across splits).
- Metrics: accuracy, macro precision/recall/F1, confusion matrix, latency.
- Best experiment (`EXP-004`): **accuracy 0.9750**, **macro F1 0.9751**, **0.549 ms** CPU latency.
- Live API check on the held-out test set: 59/60 correct (98.3%).

## Limitations and risks

- Static poses only; dynamic gestures (wave, swipe) require temporal features.
- Landmark quality degrades under poor lighting, occlusion, or unusual camera angles.
- Class balance differs between the HaGRID bootstrap and custom sessions; retrain when adding data.
- Distribution shift is monitored (`/monitoring/drift`), but real performance monitoring needs ground-truth labels.
- Not robust to adversarial inputs or intentional spoofing.

## Promotion policy

A newly retrained model is promoted to `champion` only when:

- `num_classes` is unchanged: `new_macro_f1 >= champion_macro_f1 - 0.005`
- a new class was added: `new_macro_f1 >= 0.70`

Promotion writes `artifacts/best_model.pt`, updates the MLflow registry alias, and hot-reloads the API without a restart.

## Reproducibility

- Seeds fixed in `params.yaml` (`random_seed: 42`).
- Data and pipeline stages are versioned with DVC (`dvc.yaml`, `dvc.lock`).
- Experiments are logged to `sqlite:///mlflow.db`.
