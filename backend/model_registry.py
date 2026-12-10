DETECTOR_REGISTRY = {
    "scrfd_500m_kps": {
        "family": "scrfd",
        "model": "500m",
        "file": "scrfd_500m_kps.onnx",
        "landmarks": False,
        "format": "onnx",
    },
    "scrfd_1g": {
        "family": "scrfd",
        "model": "1g",
        "file": "scrfd_1g.onnx",
        "landmarks": False,
        "format": "onnx",
    },
    "scrfd_2.5g_kps": {
        "family": "scrfd",
        "model": "2.5g",
        "file": "scrfd_2.5g_kps.onnx",
        "landmarks": True,
        "format": "onnx",
    },
    "scrfd_10g_kps": {
        "family": "scrfd",
        "model": "10g",
        "file": "scrfd_10g_bnkps.onnx",
        "landmarks": True,
        "format": "onnx",
    },
    "scrfd_34g": {
        "family": "scrfd",
        "model": "34g",
        "file": "scrfd_34g.onnx",
        "landmarks": False,
        "format": "onnx",
    },
}

RECOGNIZER_REGISTRY = {
    "arcface_r50": {
        "family": "arcface",
        "backbone": "r50",
        "file": "arcface_r50.onnx",
    },
    "arcface_r100": {
        "family": "arcface",
        "backbone": "r100",
        "file": "arcface_r100.onnx",
    },
    "adaface_ir50": {
        "family": "adaface",
        "backbone": "ir50",
        "file": "adaface_ir50.onnx",
    },
    "adaface_ir101": {
        "family": "adaface",
        "backbone": "ir101",
        "file": "adaface_ir101.onnx",
    },
    "mobilefacenet": {
        "family": "mobilefacenet",
        "backbone": "mobile",
        "file": "mobilefacenet.onnx",
    },
}
