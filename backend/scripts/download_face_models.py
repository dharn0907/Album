from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
DETECTOR_DIR = ROOT / "models" / "detectors"
RECOGNIZER_DIR = ROOT / "models" / "recognizers"
DETECTOR_DIR.mkdir(parents=True, exist_ok=True)
RECOGNIZER_DIR.mkdir(parents=True, exist_ok=True)

INSIGHTFACE_RELEASE = "https://github.com/deepinsight/insightface/releases/download/model-zoo"
ADAFACE_RELEASE = "https://github.com/yakhyo/adaface-onnx/releases/download/weights"
SCRFD_34G_URL = "https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/main/34g.onnx"

# SHA-256 values are for the official InsightFace model-zoo ZIP assets and the
# pinned SCRFD-34G ONNX mirror. AdaFace release files are validated as ONNX
# graphs and by their expected 112x112 / 512-dimensional interface.
PACKS = {
    "buffalo_l.zip": "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
    "antelopev2.zip": "8e182f14fc6e80b3bfa375b33eb6cff7ee05d8ef7633e738d1c89021dcf0c5c5",
    "buffalo_sc.zip": "57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72",
}
SCRFD_34G_SHA256 = "5fb6dce6dbdb3a2866ec401297fca008fbd48ea768ed2edb33546a8d7c3ae39d"

def download(url: str, expected_sha256: str | None = None) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Album-Face-Model-Installer/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        data = response.read()
    if not data or len(data) < 1024:
        raise RuntimeError(f"Download appears incomplete: {url}")
    if expected_sha256:
        actual = hashlib.sha256(data).hexdigest()
        if actual.lower() != expected_sha256.lower():
            raise RuntimeError(f"SHA-256 mismatch for {url}: {actual}")
    return data

def extract_model(pack_name: str, member: str, destination: Path) -> None:
    if destination.is_file() and destination.stat().st_size > 1024:
        print(f"Already present: {destination.name}")
        return
    url = f"{INSIGHTFACE_RELEASE}/{pack_name}"
    print(f"Downloading {pack_name}...")
    archive = download(url, PACKS[pack_name])
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        matches = [name for name in zf.namelist() if Path(name).name == member]
        if not matches:
            raise RuntimeError(f"{member} was not found in {pack_name}")
        destination.write_bytes(zf.read(matches[0]))
    print(f"  Installed {destination.relative_to(ROOT)} ({destination.stat().st_size / 1024 / 1024:.1f} MB)")

def install_file(url: str, destination: Path, expected_sha256: str | None = None) -> None:
    if destination.is_file() and destination.stat().st_size > 1024:
        print(f"Already present: {destination.name}")
        return
    print(f"Downloading {destination.name}...")
    data = download(url, expected_sha256)
    destination.write_bytes(data)
    print(f"  Installed {destination.relative_to(ROOT)} ({len(data) / 1024 / 1024:.1f} MB)")

def verify(path: Path, expected_outputs: int | None = None) -> None:
    if not path.is_file():
        raise RuntimeError(f"Missing model: {path}")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError(f"{path.name}: expected one input and one output")
    shape = inputs[0].shape
    if len(shape) != 4 or shape[1:] != [3, 112, 112]:
        raise RuntimeError(f"{path.name}: unsupported input shape {shape}")
    out_shape = outputs[0].shape
    if len(out_shape) != 2 or out_shape[-1] != 512:
        raise RuntimeError(f"{path.name}: expected 512-D output, got {out_shape}")
    print(f"  OK {path.name}: input={shape}, output={out_shape}")

def main() -> int:
    print("Face model installer for Album")
    print("The public InsightFace pretrained weights are restricted to non-commercial research unless separately licensed.")
    print("AdaFace pretrained weights also require checking the upstream license before commercial use.")
    answer = input("Continue with these model downloads for local evaluation? [y/N] ").strip().lower()
    if answer not in {"y", "yes"}:
        print("Cancelled. No files were downloaded.")
        return 0

    try:
        install_file(SCRFD_34G_URL, DETECTOR_DIR / "scrfd_34g.onnx", SCRFD_34G_SHA256)
        detector = ort.InferenceSession(str(DETECTOR_DIR / "scrfd_34g.onnx"), providers=["CPUExecutionProvider"])
        if len(detector.get_outputs()) not in (6, 9):
            raise RuntimeError("SCRFD-34G graph has an unsupported output count.")

        extract_model("buffalo_l.zip", "w600k_r50.onnx", RECOGNIZER_DIR / "arcface_r50.onnx")
        extract_model("antelopev2.zip", "glintr100.onnx", RECOGNIZER_DIR / "arcface_r100.onnx")
        install_file(f"{ADAFACE_RELEASE}/adaface_ir_50.onnx", RECOGNIZER_DIR / "adaface_ir50.onnx")
        install_file(f"{ADAFACE_RELEASE}/adaface_ir_101.onnx", RECOGNIZER_DIR / "adaface_ir101.onnx")
        extract_model("buffalo_sc.zip", "w600k_mbf.onnx", RECOGNIZER_DIR / "mobilefacenet.onnx")

        print("\nVerifying recognition models...")
        for filename in ("arcface_r50.onnx", "arcface_r100.onnx", "adaface_ir50.onnx", "adaface_ir101.onnx", "mobilefacenet.onnx"):
            verify(RECOGNIZER_DIR / filename)

        print("\nAll selected models are downloaded and passed ONNX interface checks.")
        print("SCRFD-34G is a box-only detector; recognition uses the backend's bounding-box crop fallback.")
        return 0
    except Exception as exc:
        print(f"\nMODEL INSTALLATION FAILED: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
