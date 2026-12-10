import os
from dotenv import load_dotenv

load_dotenv()

# Independent model selection
FACE_DETECTOR = os.getenv("FACE_DETECTOR", "scrfd_10g_kps")
FACE_RECOGNIZER = os.getenv("FACE_RECOGNIZER", "arcface_r50")

# Inference
DEVICE = "cuda"

# Detection
DETECTION_THRESHOLD = 0.60
INPUT_SIZE = (640, 640)

# Recognition/search
SIMILARITY_THRESHOLD = 0.55  # Provisional threshold; validate with representative positive/negative pairs.
USE_FAISS = True
FAISS_INDEX_TYPE = "IndexFlatIP"
NORMALIZE_EMBEDDINGS = True

# Image processing
MAX_IMAGE_SIZE = 4096
