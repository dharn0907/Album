from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os

import cv2
import numpy as np
import onnxruntime as ort

from config import DETECTION_THRESHOLD, INPUT_SIZE, FACE_DETECTOR
from model_registry import DETECTOR_REGISTRY


@dataclass
class FaceDetection:
    bbox: tuple[float, float, float, float]
    confidence: float
    landmarks: np.ndarray | None


class SCRFDDetector:
    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2
    NUM_LANDMARKS = 5

    def __init__(
        self,
        model_path: str | Path | None = None,
        input_size: int = INPUT_SIZE[0],
        confidence_threshold: float = DETECTION_THRESHOLD,
        nms_threshold: float = 0.4,
        model_name: str | None = None,
    ):
        self.model_name = model_name or FACE_DETECTOR

        if self.model_name not in DETECTOR_REGISTRY:
            raise ValueError(
                f"Unknown detector: {self.model_name}. "
                f"Available: {list(DETECTOR_REGISTRY)}"
            )

        self.model_config = DETECTOR_REGISTRY[self.model_name]

        if self.model_config["family"] != "scrfd":
            raise ValueError(f"Unsupported detector family: {self.model_config['family']}")

        self.model_path = Path(
            model_path or (
                Path(__file__).resolve().parents[1]
                / "models"
                / "detectors"
                / self.model_config["file"]
            )
        )

        self.input_size = int(input_size)
        self.confidence_threshold = float(confidence_threshold)
        self.nms_threshold = float(nms_threshold)

        if not self.model_path.is_file():
            raise FileNotFoundError(f"SCRFD model not found: {self.model_path}")

        if not 0 < self.confidence_threshold < 1:
            raise ValueError("Confidence threshold must be between 0 and 1.")

        if not 0 < self.nms_threshold < 1:
            raise ValueError("NMS threshold must be between 0 and 1.")

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = max(0, int(os.getenv("ORT_INTRA_OP_THREADS", "6")))
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry(
            "session.intra_op.allow_spinning",
            os.getenv("ORT_INTRA_OP_ALLOW_SPINNING", "1"),
        )

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        self.input_name = self.session.get_inputs()[0].name
        output_count = len(self.session.get_outputs())

        if output_count not in (6, 9):
            raise RuntimeError(
                f"Unsupported SCRFD output count: {output_count}. Expected 6 or 9."
            )

        self.has_landmarks = output_count == 9

        if self.has_landmarks != self.model_config["landmarks"]:
            raise RuntimeError(
                f"Registry landmark setting does not match model outputs for "
                f"{self.model_name}: registry={self.model_config['landmarks']}, "
                f"outputs={output_count}."
            )

        print("SCRFD detector loaded.")
        print(f"Selected model: {self.model_name}")
        print(f"Model file: {self.model_path.name}")
        print(f"Landmarks: {self.has_landmarks}")
        print(f"Providers: {self.session.get_providers()}")

    def _preprocess(self, image: np.ndarray):
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array.")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image.")

        height, width = image.shape[:2]

        if height < 1 or width < 1:
            raise ValueError("Image dimensions must be non-zero.")

        scale = self.input_size / max(height, width)
        resized_width = round(width * scale)
        resized_height = round(height * scale)

        resized = cv2.resize(
            image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )

        canvas = np.zeros(
            (self.input_size, self.input_size, 3),
            dtype=np.uint8,
        )
        canvas[:resized_height, :resized_width] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) - 127.5) / 128.0
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.ascontiguousarray(tensor[None, ...])

        return tensor, scale, (width, height)

    @staticmethod
    @lru_cache(maxsize=16)
    def _anchor_centers(height, width, stride):
        grid_y, grid_x = np.meshgrid(
            np.arange(height),
            np.arange(width),
            indexing="ij",
        )

        centers = np.stack(
            [grid_x, grid_y],
            axis=-1,
        ).reshape(-1, 2).astype(np.float32)

        centers *= stride
        return np.repeat(centers, 2, axis=0)

    @staticmethod
    def _decode_boxes(centers, distances, stride):
        distances = distances * stride
        boxes = np.empty_like(distances)

        boxes[:, 0] = centers[:, 0] - distances[:, 0]
        boxes[:, 1] = centers[:, 1] - distances[:, 1]
        boxes[:, 2] = centers[:, 0] + distances[:, 2]
        boxes[:, 3] = centers[:, 1] + distances[:, 3]

        return boxes

    def _decode_landmarks(self, centers, offsets, stride):
        points = offsets.reshape(-1, self.NUM_LANDMARKS, 2)
        return centers[:, None, :] + points * stride

    def _nms(self, boxes, scores):
        if len(boxes) == 0:
            return []

        xywh = [
            [
                float(x1),
                float(y1),
                float(max(0.0, x2 - x1)),
                float(max(0.0, y2 - y1)),
            ]
            for x1, y1, x2, y2 in boxes
        ]

        indices = cv2.dnn.NMSBoxes(
            xywh,
            scores.astype(float).tolist(),
            self.confidence_threshold,
            self.nms_threshold,
        )

        if indices is None or len(indices) == 0:
            return []

        return np.asarray(indices).reshape(-1).tolist()

    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        tensor, scale, (original_width, original_height) = self._preprocess(image)

        outputs = self.session.run(None, {self.input_name: tensor})

        all_boxes = []
        all_scores = []
        all_landmarks = []

        for level, stride in enumerate(self.STRIDES):
            scores = outputs[level][0].reshape(-1)
            bbox_distances = outputs[3 + level][0]

            feature_size = self.input_size // stride
            centers = self._anchor_centers(feature_size, feature_size, stride)

            if len(centers) != len(scores):
                raise RuntimeError(
                    f"Unexpected output size at stride {stride}: "
                    f"{len(scores)} scores, {len(centers)} anchors."
                )

            keep = scores >= self.confidence_threshold

            if not np.any(keep):
                continue

            selected_centers = centers[keep]

            boxes = self._decode_boxes(
                selected_centers,
                bbox_distances[keep],
                stride,
            )

            all_boxes.append(boxes)
            all_scores.append(scores[keep])

            if self.has_landmarks:
                landmark_offsets = outputs[6 + level][0]
                landmarks = self._decode_landmarks(
                    selected_centers,
                    landmark_offsets[keep],
                    stride,
                )
                all_landmarks.append(landmarks)

        if not all_boxes:
            return []

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)

        if self.has_landmarks:
            landmarks = np.concatenate(all_landmarks, axis=0)
        else:
            landmarks = None

        keep_indices = self._nms(boxes, scores)
        detections = []

        for index in keep_indices:
            box = boxes[index] / scale

            box[[0, 2]] = np.clip(box[[0, 2]], 0, original_width)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, original_height)

            points = None

            if landmarks is not None:
                points = landmarks[index] / scale
                points[:, 0] = np.clip(points[:, 0], 0, original_width)
                points[:, 1] = np.clip(points[:, 1], 0, original_height)
                points = points.astype(np.float32)

            detections.append(
                FaceDetection(
                    bbox=tuple(float(v) for v in box),
                    confidence=float(scores[index]),
                    landmarks=points,
                )
            )

        return detections
