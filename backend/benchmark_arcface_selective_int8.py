from __future__ import annotations

import argparse
import os
import re
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

from services.scrfd_detector import SCRFDDetector
from services.face_recognizer import FaceRecognizer


class FaceCalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: list[np.ndarray]):
        self.input_name = input_name
        self.samples = samples
        self.rewind()

    def get_next(self):
        if self.index >= len(self.samples):
            return None
        sample = self.samples[self.index]
        self.index += 1
        return {self.input_name: sample}

    def rewind(self):
        self.index = 0


def load_face_samples(album_id: str, max_photos: int, max_faces: int):
    backend_dir = Path(__file__).resolve().parent
    db_path = backend_dir / "database" / "album.db"
    with sqlite3.connect(db_path) as connection:
        album = connection.execute(
            "SELECT name FROM albums WHERE id = ?", (album_id,)
        ).fetchone()
        rows = connection.execute(
            "SELECT filename FROM photos WHERE album_id = ? ORDER BY created_at LIMIT ?",
            (album_id, max(1, max_photos)),
        ).fetchall()

    if album is None:
        raise SystemExit("Album not found.")
    if not rows:
        raise SystemExit("No photos found for this album.")

    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", album[0].strip()).strip("_").lower()
    album_folder = f"{(safe_name or 'album')[:40]}_{album_id[:8]}"
    album_photos = backend_dir / "database" / "albums" / album_folder / "photos"

    detector = SCRFDDetector()
    recognizer = FaceRecognizer()
    samples: list[np.ndarray] = []
    photos_read = 0

    for (filename,) in rows:
        image = cv2.imread(str(album_photos / filename))
        if image is None:
            continue
        photos_read += 1
        for detection in detector.detect(image):
            if detection.landmarks is not None:
                face = recognizer.align_face(image, detection.landmarks)
            else:
                face = recognizer.crop_face(image, detection.bbox)
            samples.append(recognizer.preprocess(face))
            if len(samples) >= max_faces:
                break
        if len(samples) >= max_faces:
            break

    if len(samples) < 32:
        raise SystemExit(
            f"Only {len(samples)} calibration faces found; need at least 32."
        )

    print(
        f"[CALIBRATION DATA] photos_read={photos_read} | "
        f"faces={len(samples)} | album database unchanged"
    )
    return recognizer, samples


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark a separate selective-INT8 ArcFace experiment; leaves the active model and album data untouched."
    )
    parser.add_argument("--album-id", required=True)
    parser.add_argument("--max-photos", type=int, default=80)
    parser.add_argument("--max-calibration-faces", type=int, default=512)
    parser.add_argument("--max-benchmark-faces", type=int, default=192)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    os.environ["ORT_INTRA_OP_THREADS"] = str(max(1, args.threads))
    os.environ["FACE_EMBEDDING_BATCH_SIZE"] = str(max(1, args.batch_size))

    backend_dir = Path(__file__).resolve().parent
    model_dir = backend_dir / "models" / "recognizers"
    model_dir.mkdir(parents=True, exist_ok=True)
    original_path = model_dir / "arcface_r50.onnx"
    int8_path = model_dir / "arcface_r50_selective_int8_test.onnx"

    if not original_path.is_file():
        raise SystemExit(f"Original ArcFace model not found: {original_path}")

    recognizer, all_samples = load_face_samples(
        args.album_id, args.max_photos, args.max_calibration_faces + args.max_benchmark_faces
    )
    calibration_samples = all_samples[:args.max_calibration_faces]
    benchmark_samples = all_samples[args.max_calibration_faces:args.max_calibration_faces + args.max_benchmark_faces]
    if len(calibration_samples) < 32 or len(benchmark_samples) < 32:
        raise SystemExit(
            f"Need at least 32 calibration and 32 held-out benchmark faces; "
            f"got calibration={len(calibration_samples)}, benchmark={len(benchmark_samples)}. "
            "Increase --max-photos."
        )
    print(
        f"[DATA SPLIT] calibration_faces={len(calibration_samples)} | "
        f"held_out_benchmark_faces={len(benchmark_samples)}"
    )
    model = onnx.load(str(original_path))
    input_name = recognizer.input_name
    conv_nodes = [node.name for node in model.graph.node if node.op_type == "Conv" and node.name]
    selected_count = max(1, len(conv_nodes) // 2)
    selected_nodes = conv_nodes[:selected_count]
    if not selected_nodes:
        raise SystemExit("No named Conv nodes found to quantize.")

    print(
        f"[QUANTIZATION] Selective QDQ: quantizing {len(selected_nodes)}/{len(conv_nodes)} "
        "Conv nodes (first half); remaining Conv nodes and Gemm stay FP32."
    )
    quantize_static(
        model_input=str(original_path),
        model_output=str(int8_path),
        calibration_data_reader=FaceCalibrationReader(
            input_name, calibration_samples
        ),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        # Per-tensor quantization avoids the DequantizeLinear axis attribute,
        # which is not valid under this model's original opset 11.
        per_channel=False,
        op_types_to_quantize=["Conv"],
        nodes_to_quantize=selected_nodes,
        extra_options={
            "ActivationSymmetric": False,
            "WeightSymmetric": True,
        },
    )
    onnx.checker.check_model(onnx.load(str(int8_path)))
    print(f"[QUANTIZATION] Test model created: {int8_path.name}")

    # Held-out faces were not used for calibration.
    original_session = recognizer.session
    int8_session = ort.InferenceSession(
        str(int8_path),
        sess_options=original_session.get_session_options(),
        providers=["CPUExecutionProvider"],
    )

    def run_session(session, samples):
        input_meta = session.get_inputs()[0]
        output_meta = session.get_outputs()[0]
        input_name_local = input_meta.name
        output_name_local = output_meta.name
        declared_batch = input_meta.shape[0]
        batch_size = (
            declared_batch
            if isinstance(declared_batch, int) and declared_batch > 0
            else max(1, args.batch_size)
        )
        outputs = []
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            count = len(chunk)
            if isinstance(declared_batch, int) and declared_batch > 0 and count < batch_size:
                chunk = chunk + [chunk[-1]] * (batch_size - count)
            batch = np.ascontiguousarray(np.concatenate(chunk, axis=0), dtype=np.float32)
            result = session.run([output_name_local], {input_name_local: batch})[0]
            result = np.asarray(result, dtype=np.float32).reshape(len(chunk), -1)[:count]
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            if not np.all(np.isfinite(result)) or np.any(norms <= 1e-12):
                raise RuntimeError("Model produced invalid embeddings.")
            outputs.append(result / norms)
        return np.concatenate(outputs, axis=0)

    print(
        f"[BENCHMARK] faces={len(benchmark_samples)} | "
        f"threads={args.threads} | batch={args.batch_size}"
    )
    reference = run_session(original_session, benchmark_samples)
    candidate = run_session(int8_session, benchmark_samples)

    for label, session in (("FP32", original_session), ("INT8", int8_session)):
        run_session(session, benchmark_samples[: min(16, len(benchmark_samples))])
        timings = []
        for _ in range(3):
            started = time.perf_counter()
            run_session(session, benchmark_samples)
            timings.append(time.perf_counter() - started)
        elapsed = float(np.median(timings))
        rate = len(benchmark_samples) / elapsed if elapsed else 0.0
        print(
            f"[SPEED RESULT] model={label} | median_elapsed={elapsed:.2f}s | "
            f"faces/sec={rate:.2f}"
        )

    cosine = np.sum(reference * candidate, axis=1)
    print(
        f"[EMBEDDING COMPARISON] INT8 vs FP32 | "
        f"min_cosine={float(np.min(cosine)):.6f} | "
        f"mean_cosine={float(np.mean(cosine)):.6f} | "
        f"below_0.99={int(np.sum(cosine < 0.99))}/{len(cosine)}"
    )
    print(
        "[SAFETY] Active arcface_r50.onnx and album database were not modified. "
        "This is a held-out embedding-drift screen, not a labeled identity-accuracy test. "
        "Do not promote this model without a labeled verification benchmark."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
