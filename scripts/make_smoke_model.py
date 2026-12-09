"""Create a deterministic checkpoint so CI can smoke-test the real prediction path."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classifier import GestureMLP, save_checkpoint, set_seed  # noqa: E402
from src.serving.inference import DEFAULT_CLASSES  # noqa: E402
from src.vision.landmarks import NUM_FEATURES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a tiny GestureOps checkpoint for smoke tests.")
    parser.add_argument("--output", default="artifacts/best_model.pt")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    class_names = list(DEFAULT_CLASSES)
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        classes = {int(k): str(v) for k, v in config["classes"].items()}
        class_names = [classes[i] for i in sorted(classes)]

    set_seed(0)
    model = GestureMLP(
        input_dim=NUM_FEATURES,
        hidden_dims=(32,),
        num_classes=len(class_names),
        dropout=0.0,
    )
    output = Path(args.output)
    save_checkpoint(
        model,
        output,
        metadata={
            "run_name": "smoke-test",
            "class_names": class_names,
            "test_metrics": {"f1_macro": 0.0, "accuracy": 0.0, "inference_latency_ms": 0.0},
        },
    )
    print(f"Wrote smoke-test checkpoint with {len(class_names)} classes to {output}")


if __name__ == "__main__":
    main()
