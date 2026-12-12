from __future__ import annotations

from pathlib import Path
import os

import cv2
import numpy as np
import onnxruntime as ort

from config import FACE_RECOGNIZER
from model_registry import RECOGNIZER_REGISTRY

# Standard five-point 112x112 face alignment template.
REFERENCE_LANDMARKS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class FaceRecognizer:
    INPUT_SIZE = (112, 112)
    EMBEDDING_SIZE = 512

    def __init__(self, model_name: str | None = None, model_path=None):
        self.model_name = model_name or FACE_RECOGNIZER

        if self.model_name not in RECOGNIZER_REGISTRY:
            raise ValueError(
                f"Unknown recognizer: {self.model_name}. "
                f"Available: {list(RECOGNIZER_REGISTRY)}"
            )

        self.model_config = RECOGNIZER_REGISTRY[self.model_name]

        self.model_path = Path(
            model_path or (
                Path(__file__).resolve().parents[1]
                / "models"
                / "recognizers"
                / self.model_config["file"]
            )
        )

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Recognizer model not found: {self.model_path}"
            )

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = max(0, int(os.getenv("ORT_INTRA_OP_THREADS", "0")))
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

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()

        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(
                "Expected one input and one output for the recognizer."
            )

        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

        input_shape = inputs[0].shape

        if len(input_shape) != 4:
            raise RuntimeError(
                f"Expected NCHW input, received: {input_shape}"
            )

        if input_shape[1:] != [3, 112, 112]:
            raise RuntimeError(
                f"Unsupported recognizer input shape: {input_shape}"
            )

        print("Face recognizer loaded.")
        print(f"Selected model: {self.model_name}")
        print(f"Model file: {self.model_path.name}")
        print(f"Input shape: {input_shape}")
        print(f"Output shape: {outputs[0].shape}")
        print(f"Providers: {self.session.get_providers()}")

    @staticmethod
    def align_face(
        image: np.ndarray,
        landmarks: np.ndarray,
    ) -> np.ndarray:
        landmarks = np.asarray(landmarks, dtype=np.float32)

        if landmarks.shape != (5, 2):
            raise ValueError("Expected five facial landmarks with shape (5, 2).")

        transform, _ = cv2.estimateAffinePartial2D(
            landmarks,
            REFERENCE_LANDMARKS,
            method=cv2.LMEDS,
        )

        if transform is None:
            raise ValueError("Face alignment failed.")

        return cv2.warpAffine(
            image,
            transform,
            FaceRecognizer.INPUT_SIZE,
            borderValue=(0, 0, 0),
        )

    @staticmethod
    def crop_face(
        image: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> np.ndarray:
        height, width = image.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)

        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(x1 + 1, min(x2, width))
        y2 = max(y1 + 1, min(y2, height))

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            raise ValueError("Face crop is empty.")

        return cv2.resize(
            crop,
            FaceRecognizer.INPUT_SIZE,
            interpolation=cv2.INTER_LINEAR,
        )

    def preprocess(self, face: np.ndarray) -> np.ndarray:
        if face is None or not isinstance(face, np.ndarray):
            raise ValueError("A valid face image is required.")

        if face.ndim != 3 or face.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR face image.")

        resized = cv2.resize(
            face,
            self.INPUT_SIZE,
            interpolation=cv2.INTER_LINEAR,
        )

        # AdaFace ONNX exports from yakhyo/adaface-onnx use BGR input;
        # InsightFace ArcFace and MobileFaceNet exports use RGB input.
        model_input = resized if self.model_config["family"] == "adaface" else cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Normalize in-place to avoid allocating two additional full-size arrays.
        tensor = model_input.astype(np.float32)
        tensor -= 127.5
        tensor /= 127.5

        tensor = np.transpose(tensor, (2, 0, 1))
        return np.ascontiguousarray(tensor[None, ...])

    def get_embeddings(
        self,
        faces: list[tuple[np.ndarray, np.ndarray | None]],
    ) -> list[np.ndarray]:
        """Generate normalized embeddings in batches without changing model inputs.

        Each item is (face_image, optional_five_point_landmarks). Preprocessed
        tensors are written into one contiguous array to avoid the intermediate
        list + np.stack copies used by the previous implementation.
        """
        if not faces:
            return []

        # Allocate the final contiguous batch buffer once. Each face still uses
        # the same alignment, resize, color conversion and normalization path.
        prepared = np.empty(
            (len(faces), 3, *self.INPUT_SIZE),
            dtype=np.float32,
        )
        for index, (face, landmarks) in enumerate(faces):
            if landmarks is not None:
                face = self.align_face(face, landmarks)
            prepared[index] = self.preprocess(face)[0]

        configured_batch = int(os.getenv("FACE_EMBEDDING_BATCH_SIZE", "32"))
        configured_batch = max(1, min(configured_batch, 128))
        declared_batch = self.session.get_inputs()[0].shape[0]

        if isinstance(declared_batch, int) and declared_batch > 0:
            batch_size = declared_batch
        else:
            batch_size = configured_batch

        embeddings = []
        for start in range(0, len(prepared), batch_size):
            chunk = prepared[start:start + batch_size]
            actual_count = len(chunk)

            if (
                isinstance(declared_batch, int)
                and declared_batch > 0
                and actual_count < batch_size
            ):
                padding = np.repeat(
                    chunk[-1:],
                    batch_size - actual_count,
                    axis=0,
                )
                batch_tensor = np.concatenate((chunk, padding), axis=0)
            else:
                batch_tensor = chunk

            output = self.session.run(
                [self.output_name],
                {self.input_name: batch_tensor},
            )[0]
            output = np.asarray(output, dtype=np.float32).reshape(
                len(batch_tensor), -1
            )[:actual_count]

            if output.shape[1] != self.EMBEDDING_SIZE:
                raise RuntimeError(
                    f"Expected {self.EMBEDDING_SIZE}-dimensional embeddings, "
                    f"received {output.shape}."
                )

            if not np.all(np.isfinite(output)):
                raise RuntimeError("Recognizer produced non-finite values.")

            norms = np.linalg.norm(output, axis=1, keepdims=True)
            if np.any(norms <= 1e-12):
                raise RuntimeError("Recognizer produced a zero embedding.")

            normalized = output / norms
            embeddings.extend(normalized)

        return embeddings

    def get_embedding(
        self,
        face: np.ndarray,
        landmarks: np.ndarray | None = None,
    ) -> np.ndarray:
        return self.get_embeddings([(face, landmarks)])[0]

    def get_embeddings_from_detections(
        self,
        image: np.ndarray,
        detections,
    ) -> list[np.ndarray]:
        face_inputs = []
        for detection in detections:
            if detection.landmarks is not None:
                face_inputs.append((image, detection.landmarks))
            else:
                face_inputs.append((self.crop_face(image, detection.bbox), None))
        return self.get_embeddings(face_inputs)

    def get_embedding_from_detection(
        self,
        image: np.ndarray,
        detection,
    ) -> np.ndarray:
        return self.get_embeddings_from_detections(image, [detection])[0]
