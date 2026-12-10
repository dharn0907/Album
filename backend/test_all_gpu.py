import os
import gc
import numpy as np
import torch
import onnxruntime as ort
from pathlib import Path

dll_dir = os.add_dll_directory(
    str(Path(torch.__file__).parent / "lib")
)

print("GPU:", torch.cuda.get_device_name(0))
print("Available providers:", ort.get_available_providers())

folders = [
    Path("models/detectors"),
    Path("models/recognizers"),
]

for folder in folders:
    for path in sorted(folder.glob("*.onnx")):
        print(f"\nTesting: {path.name}")

        try:
            session = ort.InferenceSession(
                str(path),
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            )

            inp = session.get_inputs()[0]
            shape = [
                dim if isinstance(dim, int) and dim > 0 else 1
                for dim in inp.shape
            ]

            data = np.random.randn(*shape).astype(np.float32)

            outputs = session.run(None, {inp.name: data})

            finite = all(np.isfinite(x).all() for x in outputs)

            print("Active providers:", session.get_providers())
            print("Input shape:", shape)
            print("Output shapes:", [x.shape for x in outputs])
            print("Finite outputs:", finite)
            print("GPU inference:", "PASSED" if finite else "FAILED")

            del session, outputs, data
            gc.collect()

        except Exception as e:
            print("GPU INFERENCE FAILED:", repr(e))

