from pathlib import Path
import onnx
import onnxruntime as ort

folders = [
    Path("models/detectors"),
    Path("models/recognizers"),
]

for folder in folders:
    print(f"\n{'=' * 65}\n{folder}\n{'=' * 65}")

    for path in sorted(folder.glob("*.onnx")):
        print(f"\nChecking: {path.name}")

        try:
            model = onnx.load(str(path))
            onnx.checker.check_model(model)

            session = ort.InferenceSession(
                str(path),
                providers=["CPUExecutionProvider"]
            )

            print("ONNX structure: PASSED")
            print("Input:", [
                (x.name, x.shape, x.type)
                for x in session.get_inputs()
            ])
            print("Outputs:", [
                (x.name, x.shape, x.type)
                for x in session.get_outputs()
            ])
            print("Runtime loading: PASSED")

        except Exception as exc:
            print("FAILED:", str(exc))
