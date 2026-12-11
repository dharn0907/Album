from __future__ import annotations

import argparse
import os
import re
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def compare_detections(reference, candidate, threshold=0.5):
    matched_ious = []
    unmatched_reference = 0
    unmatched_candidate = 0

    for ref, cand in zip(reference, candidate):
        pairs = []
        for i, a in enumerate(ref):
            for j, b in enumerate(cand):
                pairs.append((box_iou(a.bbox, b.bbox), i, j))
        pairs.sort(reverse=True)
        used_ref, used_cand = set(), set()
        for score, i, j in pairs:
            if score < threshold:
                break
            if i not in used_ref and j not in used_cand:
                used_ref.add(i)
                used_cand.add(j)
                matched_ious.append(score)
        unmatched_reference += len(ref) - len(used_ref)
        unmatched_candidate += len(cand) - len(used_cand)

    return matched_ious, unmatched_reference, unmatched_candidate


def main():
    parser = argparse.ArgumentParser(
        description="Read-only SCRFD detector benchmark on the same existing album photos."
    )
    parser.add_argument("--album-id", required=True)
    parser.add_argument("--max-photos", type=int, default=40)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--detectors",
        default="scrfd_10g_kps,scrfd_2.5g_kps",
    )
    args = parser.parse_args()

    backend_dir = Path(__file__).resolve().parent
    db_path = backend_dir / "database" / "album.db"

    with sqlite3.connect(db_path) as connection:
        album = connection.execute(
            "SELECT name FROM albums WHERE id = ?", (args.album_id,)
        ).fetchone()
        rows = connection.execute(
            "SELECT filename FROM photos WHERE album_id = ? ORDER BY created_at LIMIT ?",
            (args.album_id, max(1, args.max_photos)),
        ).fetchall()

    if album is None:
        raise SystemExit("Album not found.")
    if not rows:
        raise SystemExit("No photos found for this album ID.")

    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", album[0].strip()).strip("_").lower()
    album_folder = f"{(safe_name or 'album')[:40]}_{args.album_id[:8]}"
    photo_dir = backend_dir / "database" / "albums" / album_folder / "photos"

    os.environ["ORT_INTRA_OP_THREADS"] = str(max(1, args.threads))

    # Load each image once so every detector receives identical decoded pixels.
    images = []
    read_seconds = 0.0
    for (filename,) in rows:
        started = time.perf_counter()
        image = cv2.imread(str(photo_dir / filename))
        read_seconds += time.perf_counter() - started
        if image is not None:
            images.append((filename, image))

    if not images:
        raise SystemExit("No readable photos found.")

    detector_names = [name.strip() for name in args.detectors.split(",") if name.strip()]
    if len(detector_names) < 2:
        raise SystemExit("Provide at least two detector names for comparison.")

    print(
        f"[DETECTOR BENCHMARK] photos={len(images)} | "
        f"threads={args.threads} | image_read={read_seconds:.2f}s"
    )
    print("[DETECTOR BENCHMARK] Read-only: album photos, embeddings and FAISS are not modified.")

    all_results = {}
    for detector_name in detector_names:
        from services.scrfd_detector import SCRFDDetector

        detector = SCRFDDetector(model_name=detector_name)
        # Warm up with up to three photos; do not include warm-up in timing.
        for _, image in images[:3]:
            detector.detect(image)

        per_photo = []
        started = time.perf_counter()
        total_faces = 0
        for filename, image in images:
            detections = detector.detect(image)
            per_photo.append(detections)
            total_faces += len(detections)
        elapsed = time.perf_counter() - started
        all_results[detector_name] = per_photo

        print(
            f"[DETECTOR RESULT] model={detector_name} | "
            f"elapsed={elapsed:.2f}s | photos/sec={len(images) / elapsed:.2f} | "
            f"faces/sec={total_faces / elapsed:.2f} | "
            f"faces={total_faces} | avg_faces/photo={total_faces / len(images):.2f}"
        )
        del detector

    reference_name = detector_names[0]
    for candidate_name in detector_names[1:]:
        ious, missing_ref, extra_candidate = compare_detections(
            all_results[reference_name], all_results[candidate_name]
        )
        mean_iou = float(np.mean(ious)) if ious else 0.0
        print(
            f"[DETECTION COMPARISON] reference={reference_name} | "
            f"candidate={candidate_name} | matched={len(ious)} | "
            f"mean_bbox_iou={mean_iou:.4f} | "
            f"reference_unmatched={missing_ref} | "
            f"candidate_unmatched={extra_candidate}"
        )


if __name__ == "__main__":
    main()
