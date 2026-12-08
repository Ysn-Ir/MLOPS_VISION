"""Interactive webcam dataset collector for GestureOps.

Usage:
    python -m src.data.collect
    python -m src.data.collect --session-id session_001

Controls:
    0-5   : Select active gesture class
    r     : Toggle recording on/off
    q     : Save and quit
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from src.vision.landmarks import NUM_LANDMARKS


def build_header() -> List[str]:
    """Return CSV column names: x0,y0,z0,...,x20,y20,z20,label,session_id."""
    cols: List[str] = []
    for i in range(NUM_LANDMARKS):
        cols.extend([f"x{i}", f"y{i}", f"z{i}"])
    cols.extend(["label", "session_id"])
    return cols


def next_session_id(raw_dir: Path) -> str:
    """Generate the next sequential session ID (e.g., session_001)."""
    existing = sorted(raw_dir.glob("session_*.csv"))
    max_num = 0
    for path in existing:
        stem = path.stem
        parts = stem.split("_")
        if len(parts) == 2 and parts[1].isdigit():
            max_num = max(max_num, int(parts[1]))
    return f"session_{max_num + 1:03d}"


def collect_session(
    config_path: str = "configs/config.yaml",
    session_id: str | None = None,
    camera_index: int | None = None,
) -> Path:
    """Run interactive webcam capture and write labeled raw landmarks to CSV."""
    import cv2
    from src.vision.camera import Camera
    from src.vision.hand_detector import HandDetector, draw_landmarks

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    classes: Dict[int, str] = {int(k): v for k, v in config["classes"].items()}
    raw_dir = Path(config["paths"]["raw_data_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    sid = session_id or next_session_id(raw_dir)
    output_path = raw_dir / f"{sid}.csv"

    cam_cfg = config["camera"]
    dev_idx = cam_cfg["device_index"] if camera_index is None else camera_index
    mp_cfg = config["mediapipe"]

    active_label = 0
    recording = False
    counts: Dict[int, int] = {k: 0 for k in classes}
    rows: List[List[object]] = []

    with (
        Camera(
            device_index=dev_idx,
            width=cam_cfg["width"],
            height=cam_cfg["height"],
            fps=cam_cfg["fps"],
            flip_horizontal=cam_cfg["flip_horizontal"],
        ) as cam,
        HandDetector(
            model_path=mp_cfg["model_path"],
            max_num_hands=mp_cfg["max_num_hands"],
            min_detection_confidence=mp_cfg["min_detection_confidence"],
            min_tracking_confidence=mp_cfg["min_tracking_confidence"],
        ) as detector,
    ):
        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                continue

            detection = detector.detect(frame)
            if detection.detected and detection.landmarks is not None:
                draw_landmarks(frame, detection.landmarks)
                if recording:
                    flat = detection.landmarks.reshape(-1).tolist()
                    rows.append([*flat, active_label, sid])
                    counts[active_label] += 1

            status_text = "REC" if recording else "PAUSED"
            status_color = (0, 0, 255) if recording else (0, 200, 255)
            class_name = classes[active_label]

            cv2.putText(
                frame,
                f"Session: {sid} | [{status_text}]",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_color,
                2,
            )
            cv2.putText(
                frame,
                f"Class ({active_label}): {class_name} | Total: {len(rows)}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                "Keys: 0-9,a,b class | r rec | q save & quit",
                (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 200, 200),
                1,
            )

            cv2.imshow("GestureOps Data Collector", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("r") or key == ord(" "):
                recording = not recording
            elif ord("0") <= key <= ord("9"):
                digit = key - ord("0")
                if digit in classes:
                    active_label = digit
            elif key in (ord("a"), ord("b")):
                idx = 10 + (key - ord("a"))
                if idx in classes:
                    active_label = idx

    cv2.destroyAllWindows()

    if rows:
        write_header = not output_path.exists()
        with open(output_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(build_header())
            writer.writerows(rows)
        print(f"Saved {len(rows)} samples to {output_path} (counts={counts})")
    else:
        print("No samples recorded; nothing written.")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect labeled hand landmark sessions.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--session-id", default=None, help="Optional session ID override")
    parser.add_argument("--camera", type=int, default=None, help="Override camera device index (e.g. 0 or 1)")
    args = parser.parse_args()
    collect_session(config_path=args.config, session_id=args.session_id, camera_index=args.camera)


if __name__ == "__main__":
    main()
