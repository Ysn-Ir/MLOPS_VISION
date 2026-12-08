"""Download and extract real 3D MediaPipe hand landmarks from HaGRID on Hugging Face.

Reads Parquet footer statistics across the 26 shards (~5s) to locate one pure
1,000-image row-group per target gesture class, fetches only those row-groups,
extracts 21 (x, y, z) landmarks with MediaPipe HandDetector, and writes
session-partitioned CSV files into data/raw/.

Usage:
    python -m src.data.import_hagrid --samples-per-class 250
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
import sys
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import fsspec
import numpy as np
import pyarrow.parquet as pq
import requests
import yaml

from src.data.collect import build_header
from src.vision.hand_detector import HandDetector

DATASET_ID = "Jayabalambika/hagrid-classification-512p-dataset"

# Mapping: HaGRID label ID -> (HaGRID name, GestureOps label ID)
HAGRID_TO_GESTUREOPS: Dict[int, Tuple[str, int]] = {
    8: ("palm", 0),       # OPEN_PALM
    2: ("fist", 1),       # FIST
    4: ("like", 2),       # THUMBS_UP
    9: ("peace", 3),      # VICTORY
    6: ("ok", 4),         # OK
    7: ("one", 5),        # POINTING
    1: ("dislike", 6),    # THUMBS_DOWN
    0: ("call", 7),       # CALL_ME
    11: ("rock", 8),      # ROCK
    14: ("three", 9),     # THREE
    3: ("four", 10),      # FOUR
    5: ("mute", 11),      # MUTE
}


def _list_parquet_urls() -> List[str]:
    resp = requests.get(f"https://huggingface.co/api/datasets/{DATASET_ID}", timeout=20)
    resp.raise_for_status()
    files = sorted(
        s["rfilename"]
        for s in resp.json().get("siblings", [])
        if s["rfilename"].endswith(".parquet")
    )
    return [
        f"https://huggingface.co/datasets/{DATASET_ID}/resolve/main/{name}"
        for name in files
    ]


def _inspect_shard_footer(url: str) -> Tuple[str, List[Tuple[int, int, int]]]:
    """Read Parquet footer label min/max statistics without downloading row-group data."""
    fs = fsspec.filesystem("https")
    rgs: List[Tuple[int, int, int]] = []
    with fs.open(url, "rb") as f:
        meta = pq.ParquetFile(f).metadata
    for rg_idx in range(meta.num_row_groups):
        stats = meta.row_group(rg_idx).column(2).statistics
        rgs.append((rg_idx, int(stats.min), int(stats.max)))
    return url, rgs


def _fetch_row_group_images(task: Tuple[int, str, int]) -> Tuple[int, List[bytes]]:
    h_label, url, rg_idx = task
    fs = fsspec.filesystem("https")
    with fs.open(url, "rb") as f:
        pf = pq.ParquetFile(f)
        table = pf.read_row_group(rg_idx, columns=["image"]).to_pydict()
    return h_label, [img["bytes"] for img in table["image"]]


def import_hagrid_landmarks(
    config_path: str = "configs/config.yaml",
    samples_per_class: int = 250,
    num_sessions: int = 5,
) -> Dict[int, int]:
    """Locate one pure row-group per target class, extract landmarks, and write CSV sessions."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    raw_dir = Path(config["paths"]["raw_data_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    mp_cfg = config["mediapipe"]

    urls = _list_parquet_urls()
    print(f"Scanning Parquet footers across {len(urls)} shards...", flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        shard_footers = list(pool.map(_inspect_shard_footer, urls))

    chosen_rgs: Dict[int, Tuple[str, int]] = {}
    for url, rgs in shard_footers:
        for rg_idx, min_lbl, max_lbl in rgs:
            if min_lbl == max_lbl and min_lbl in HAGRID_TO_GESTUREOPS and min_lbl not in chosen_rgs:
                chosen_rgs[min_lbl] = (url, rg_idx)

    missing = set(HAGRID_TO_GESTUREOPS.keys()) - set(chosen_rgs.keys())
    if missing:
        raise RuntimeError(f"Could not locate pure row groups for HaGRID labels: {missing}")

    print(f"Located {len(chosen_rgs)} class row groups. Downloading and extracting landmarks...", flush=True)

    session_rows: Dict[str, List[List[object]]] = {
        f"hagrid_{i + 1:03d}": [] for i in range(num_sessions)
    }
    session_names = list(session_rows.keys())
    collected_counts: Dict[int, int] = {}

    tasks = [(h_lbl, url, rg_idx) for h_lbl, (url, rg_idx) in sorted(chosen_rgs.items())]

    with HandDetector(
        model_path=mp_cfg["model_path"],
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as detector:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(_fetch_row_group_images, t): t[0] for t in tasks}
            for fut in as_completed(futures):
                h_label, imgs = fut.result()
                h_name, g_label = HAGRID_TO_GESTUREOPS[h_label]
                kept = 0
                for img_bytes in imgs:
                    if kept >= samples_per_class:
                        break
                    arr = np.frombuffer(img_bytes, dtype=np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    det = detector.detect(bgr)
                    if not det.detected or det.landmarks is None:
                        continue

                    sid = session_names[kept % num_sessions]
                    flat = det.landmarks.reshape(-1).tolist()
                    session_rows[sid].append([*flat, g_label, sid])
                    kept += 1

                collected_counts[g_label] = kept
                print(
                    f"  Class {g_label:2d} ({h_name:8s}): extracted {kept}/{samples_per_class} hand samples",
                    flush=True,
                )

    header = build_header()
    for sid, rows in session_rows.items():
        out_path = raw_dir / f"{sid}.csv"
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {out_path}", flush=True)

    return collected_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Import HaGRID landmarks via Parquet footer lookup.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--samples-per-class", type=int, default=250)
    parser.add_argument("--num-sessions", type=int, default=5)
    args = parser.parse_args()

    counts = import_hagrid_landmarks(
        config_path=args.config,
        samples_per_class=args.samples_per_class,
        num_sessions=args.num_sessions,
    )
    print("Import complete. Per-class counts:", counts, flush=True)


if __name__ == "__main__":
    main()
