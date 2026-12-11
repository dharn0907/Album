from pathlib import Path

import numpy as np
import onnxruntime as ort


BASE_DIR = Path(__file__).resolve().parent
MODEL_FOLDERS = (
    BASE_DIR / "models" / "detectors",
    BASE_DIR / "models" / "recognizers",
)


def smoke_test_model(model_path: Path) -> bool:
    print(f"\nTesting: {model_path.name}")
    try:
        session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        active_providers = session.get_providers()
        if active_providers != ["CPUExecutionProvider"]:
            raise RuntimeError(f"Unexpected providers: {active_providers}")

        input_meta = session.get_inputs()[0]
        shape = [
            dim if isinstance(dim, int) and dim > 0 else 1
            for dim in input_meta.shape
        ]
        sample = np.zeros(shape, dtype=np.float32)
        outputs = session.run(None, {input_meta.name: sample})
        finite = all(np.isfinite(output).all() for output in outputs)

        print("Active providers:", active_providers)
        print("Input shape:", shape)
        print("Output shapes:", [output.shape for output in outputs])
        print("Finite outputs:", finite)
        print("CPU inference:", "PASSED" if finite else "FAILED")
        return finite
    except Exception as error:
        print("CPU INFERENCE FAILED:", repr(error))
        return False


def main() -> None:
    available = ort.get_available_providers()
    print("Available providers:", available)
    if "CPUExecutionProvider" not in available:
        raise RuntimeError("ONNX Runtime CPUExecutionProvider is unavailable.")

    model_paths = [
        path
        for folder in MODEL_FOLDERS
        if folder.is_dir()
        for path in sorted(folder.glob("*.onnx"))
    ]
    if not model_paths:
        raise FileNotFoundError(
            "No ONNX models found under backend/models/detectors or recognizers."
        )

    results = [(path.name, smoke_test_model(path)) for path in model_paths]
    failed = [name for name, passed in results if not passed]
    print(f"\nCPU model tests: {len(results) - len(failed)}/{len(results)} passed")
    if failed:
        raise SystemExit("Failed models: " + ", ".join(failed))


if __name__ == "__main__":
    main()
