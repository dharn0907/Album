from __future__ import annotations

import argparse
import os
import re
import sqlite3
from pathlib import Path

import cv2
import numpy as np


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_detections(reference, candidate, threshold):
    pairs = []
    for i, ref in enumerate(reference):
        for j, cand in enumerate(candidate):
            pairs.append((box_iou(ref.bbox, cand.bbox), i, j))
    pairs.sort(reverse=True)
    used_ref, used_cand, matches = set(), set(), []
    for score, i, j in pairs:
        if score < threshold:
            break
        if i not in used_ref and j not in used_cand:
            used_ref.add(i)
            used_cand.add(j)
            matches.append((i, j, score))
    return matches, set(range(len(reference))) - used_ref, set(range(len(candidate))) - used_cand


def expanded_crop(image, bbox, margin=0.30):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = map(float, bbox)
    pad_x = max(8, (x2 - x1) * margin)
    pad_y = max(8, (y2 - y1) * margin)
    left = max(0, int(x1 - pad_x))
    top = max(0, int(y1 - pad_y))
    right = min(width, int(x2 + pad_x))
    bottom = min(height, int(y2 + pad_y))
    return image[top:bottom, left:right]


def draw_box(image, detection, color, label):
    x1, y1, x2, y2 = map(int, detection.bbox)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    text = f"{label} {detection.confidence:.2f}"
    cv2.putText(image, text, (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(
        description="Export visual SCRFD detector comparison images without modifying album data."
    )
    parser.add_argument("--album-id", required=True)
    parser.add_argument("--max-photos", type=int, default=40)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--reference", default="scrfd_10g_kps")
    parser.add_argument("--candidate", default="scrfd_2.5g_kps")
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
    output_dir = backend_dir / "benchmark_output" / f"detector_review_{args.album_id[:8]}"
    annotated_dir = output_dir / "annotated_photos"
    ref_crop_dir = output_dir / "unmatched_10g_crops"
    cand_crop_dir = output_dir / "unmatched_2_5g_crops"
    for directory in (annotated_dir, ref_crop_dir, cand_crop_dir):
        directory.mkdir(parents=True, exist_ok=True)

    os.environ["ORT_INTRA_OP_THREADS"] = str(max(1, args.threads))
    from services.scrfd_detector import SCRFDDetector

    reference_detector = SCRFDDetector(model_name=args.reference)
    candidate_detector = SCRFDDetector(model_name=args.candidate)

    total_ref = total_cand = total_matched = 0
    total_ref_only = total_cand_only = 0
    readable = 0

    print("[DETECTOR REVIEW] Read-only: source photos, embeddings, SQLite and FAISS are not modified.")
    print(f"[DETECTOR REVIEW] Output folder: {output_dir}")

    for photo_index, (filename,) in enumerate(rows, start=1):
        image_path = photo_dir / filename
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[SKIP] Could not read {filename}")
            continue
        readable += 1
        ref_detections = reference_detector.detect(image)
        cand_detections = candidate_detector.detect(image)
        matches, ref_only, cand_only = match_detections(
            ref_detections, cand_detections, args.iou_threshold
        )

        total_ref += len(ref_detections)
        total_cand += len(cand_detections)
        total_matched += len(matches)
        total_ref_only += len(ref_only)
        total_cand_only += len(cand_only)

        annotated = image.copy()
        for i, j, _ in matches:
            draw_box(annotated, ref_detections[i], (0, 200, 0), "MATCH")
        for i in ref_only:
            detection = ref_detections[i]
            draw_box(annotated, detection, (0, 140, 255), "10G ONLY")
            crop = expanded_crop(image, detection.bbox)
            if crop.size:
                crop_name = f"{photo_index:03d}_{Path(filename).stem}_face{i+1}.jpg"
                cv2.imwrite(str(ref_crop_dir / crop_name), crop)
        for j in cand_only:
            detection = cand_detections[j]
            draw_box(annotated, detection, (255, 180, 0), "2.5G ONLY")
            crop = expanded_crop(image, detection.bbox)
            if crop.size:
                crop_name = f"{photo_index:03d}_{Path(filename).stem}_face{j+1}.jpg"
                cv2.imwrite(str(cand_crop_dir / crop_name), crop)

        annotated_name = f"{photo_index:03d}_{Path(filename).stem}_comparison.jpg"
        cv2.imwrite(str(annotated_dir / annotated_name), annotated)
        if ref_only or cand_only:
            print(
                f"[DIFFERENCE] photo={filename} | "
                f"10G_only={len(ref_only)} | 2.5G_only={len(cand_only)}"
            )

    print(
        f"[DETECTOR REVIEW SUMMARY] photos={readable} | "
        f"10G_faces={total_ref} | 2.5G_faces={total_cand} | "
        f"matched={total_matched} | 10G_only={total_ref_only} | "
        f"2.5G_only={total_cand_only}"
    )
    print(f"[DETECTOR REVIEW DONE] Open this folder: {output_dir}")


if __name__ == "__main__":
    main()
