from __future__ import annotations

import argparse
import os
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np

from services.scrfd_detector import SCRFDDetector
from services.face_recognizer import FaceRecognizer


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark ArcFace CPU batch sizes on a small sample of an existing album. Does not modify album data."
    )
    parser.add_argument("--album-id", required=True)
    parser.add_argument("--max-photos", type=int, default=40)
    parser.add_argument("--max-faces", type=int, default=192)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-sizes", default="32,64,128")
    args = parser.parse_args()

    backend_dir = Path(__file__).resolve().parent
    database_path = backend_dir / "database" / "album.db"
    with sqlite3.connect(database_path) as connection:
        rows = connection.execute(
            "SELECT filename FROM photos WHERE album_id = ? ORDER BY created_at LIMIT ?",
            (args.album_id, max(1, args.max_photos)),
        ).fetchall()
    if not rows:
        raise SystemExit("No photos found for this album ID.")

    os.environ["ORT_INTRA_OP_THREADS"] = str(max(1, args.threads))
    os.environ["FACE_EMBEDDING_BATCH_SIZE"] = "32"

    detector = SCRFDDetector()
    recognizer = FaceRecognizer()
    print(f"[BENCHMARK CONFIG] CPU threads={args.threads} | providers={recognizer.session.get_providers()}")
    print(f"[BENCHMARK CONFIG] photos sampled={len(rows)} | max faces={args.max_faces}")

    face_inputs: list[tuple[np.ndarray, np.ndarray | None]] = []
    photos_read = 0
    detect_seconds = 0.0
    read_seconds = 0.0

    for (filename,) in rows:
        image_path = backend_dir / "database" / "albums"
        # Resolve the album's photo directory from the catalogue name and ID prefix.
        with sqlite3.connect(database_path) as connection:
            album = connection.execute(
                "SELECT name FROM albums WHERE id = ?", (args.album_id,)
            ).fetchone()
        if album is None:
            raise SystemExit("Album not found.")
        safe_name = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in album[0].strip()).strip("_").lower()
        album_folder = f"{(safe_name or 'album')[:40]}_{args.album_id[:8]}"
        image_path = backend_dir / "database" / "albums" / album_folder / "photos" / filename

        started = time.perf_counter()
        image = cv2.imread(str(image_path))
        read_seconds += time.perf_counter() - started
        if image is None:
            continue

        started = time.perf_counter()
        detections = detector.detect(image)
        detect_seconds += time.perf_counter() - started
        photos_read += 1

        for detection in detections:
            if detection.landmarks is not None:
                face_inputs.append((image, detection.landmarks))
            else:
                face_inputs.append((recognizer.crop_face(image, detection.bbox), None))
            if len(face_inputs) >= max(1, args.max_faces):
                break
        if len(face_inputs) >= max(1, args.max_faces):
            break

    if not face_inputs:
        raise SystemExit("No faces detected in the sampled photos.")

    print(
        f"[BENCHMARK SAMPLE] photos_read={photos_read} | faces={len(face_inputs)} | "
        f"image_read={read_seconds:.2f}s | detection={detect_seconds:.2f}s"
    )

    sizes = []
    for value in args.batch_sizes.split(","):
        size = int(value.strip())
        if size < 1 or size > 128:
            raise SystemExit("Batch sizes must be between 1 and 128.")
        if size not in sizes:
            sizes.append(size)

    reference = None
    results = []
    for size in sizes:
        os.environ["FACE_EMBEDDING_BATCH_SIZE"] = str(size)
        # One warm-up pass, excluded from the reported measurement.
        recognizer.get_embeddings(face_inputs[: min(16, len(face_inputs))])
        started = time.perf_counter()
        embeddings = np.asarray(recognizer.get_embeddings(face_inputs), dtype=np.float32)
        elapsed = time.perf_counter() - started
        faces_per_second = len(face_inputs) / elapsed if elapsed else 0.0
        results.append((size, elapsed, faces_per_second))
        print(
            f"[BATCH RESULT] batch={size} | elapsed={elapsed:.2f}s | "
            f"faces/sec={faces_per_second:.2f}"
        )
        if reference is None:
            reference = embeddings
        else:
            cosine = np.sum(reference * embeddings, axis=1)
            print(
                f"[ACCURACY CHECK] batch={size} vs batch={sizes[0]} | "
                f"minimum_cosine={float(np.min(cosine)):.8f} | "
                f"mean_cosine={float(np.mean(cosine)):.8f}"
            )

    best = max(results, key=lambda item: item[2])
    print(
        f"[BENCHMARK BEST] batch={best[0]} | faces/sec={best[2]:.2f} | "
        "Use this as the next indexing batch-size candidate; full indexing still needs a separate benchmark."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
