from config import FACE_DETECTOR, FACE_RECOGNIZER
from model_registry import DETECTOR_REGISTRY, RECOGNIZER_REGISTRY


def validate_model_config():
    if FACE_DETECTOR not in DETECTOR_REGISTRY:
        raise ValueError(
            f"Unknown detector: {FACE_DETECTOR}. "
            f"Available: {list(DETECTOR_REGISTRY)}"
        )

    if FACE_RECOGNIZER not in RECOGNIZER_REGISTRY:
        raise ValueError(
            f"Unknown recognizer: {FACE_RECOGNIZER}. "
            f"Available: {list(RECOGNIZER_REGISTRY)}"
        )

    detector = DETECTOR_REGISTRY[FACE_DETECTOR]

    print("Model configuration is valid.")
    print(f"Detector: {FACE_DETECTOR}")
    print(f"Landmark support: {detector['landmarks']}")
    print(f"Recognizer: {FACE_RECOGNIZER}")


if __name__ == "__main__":
    validate_model_config()
