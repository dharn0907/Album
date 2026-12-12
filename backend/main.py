from __future__ import annotations

import gc
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import io
import json
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import cv2
import faiss
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from config import FACE_DETECTOR, FACE_RECOGNIZER, SIMILARITY_THRESHOLD
from model_registry import DETECTOR_REGISTRY, RECOGNIZER_REGISTRY
from services.scrfd_detector import SCRFDDetector
from services.face_recognizer import FaceRecognizer
from sightradar_client import SightRadarClient, SightRadarError

BASE_DIR = Path(__file__).resolve().parent

# Central database stores only the album catalogue and photo metadata.
DATABASE_DIR = BASE_DIR / "database"
ALBUM_DATA_DIR = DATABASE_DIR / "albums"

# Legacy locations are retained only for one-time migration and backward-safe cleanup.
LEGACY_STORAGE_DIR = BASE_DIR / "storage" / "albums"
LEGACY_INDEX_DIR = BASE_DIR / "storage" / "faiss"

for folder in (DATABASE_DIR, ALBUM_DATA_DIR, LEGACY_STORAGE_DIR, LEGACY_INDEX_DIR):
    folder.mkdir(parents=True, exist_ok=True)

DB_PATH = DATABASE_DIR / "album.db"
MAX_UPLOAD_SIZE = 25 * 1024 * 1024
EMBEDDING_DIM = 512
MODEL_PREFERENCES_PATH = DATABASE_DIR / "model_preferences.json"
ACTIVE_FACE_DETECTOR = FACE_DETECTOR
ACTIVE_FACE_RECOGNIZER = FACE_RECOGNIZER
if MODEL_PREFERENCES_PATH.is_file():
    try:
        saved_preferences = json.loads(MODEL_PREFERENCES_PATH.read_text(encoding="utf-8"))
        if saved_preferences.get("detector") in DETECTOR_REGISTRY:
            ACTIVE_FACE_DETECTOR = saved_preferences["detector"]
        if saved_preferences.get("recognizer") in RECOGNIZER_REGISTRY:
            ACTIVE_FACE_RECOGNIZER = saved_preferences["recognizer"]
    except (OSError, ValueError):
        pass

# Keep one active CPU model pair in memory. Search requests no longer reload
# large ONNX models for every query; changing preferences replaces the pair.
_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE_KEY = None
_MODEL_CACHE_VALUE = None


def get_active_models():
    global _MODEL_CACHE_KEY, _MODEL_CACHE_VALUE
    key = (ACTIVE_FACE_DETECTOR, ACTIVE_FACE_RECOGNIZER)
    with _MODEL_CACHE_LOCK:
        if _MODEL_CACHE_KEY != key or _MODEL_CACHE_VALUE is None:
            detector = SCRFDDetector(model_name=ACTIVE_FACE_DETECTOR)
            recognizer = FaceRecognizer(model_name=ACTIVE_FACE_RECOGNIZER)
            _MODEL_CACHE_KEY = key
            _MODEL_CACHE_VALUE = (detector, recognizer)
        return _MODEL_CACHE_VALUE

app = FastAPI(title="Album Face Search API", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS albums (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS photos (
                id TEXT PRIMARY KEY,
                album_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                original_name TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(album_id) REFERENCES albums(id) ON DELETE CASCADE
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS album_index_state (
                album_id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'not_indexed',
                face_count INTEGER NOT NULL DEFAULT 0,
                photo_count INTEGER NOT NULL DEFAULT 0,
                processed_photo_count INTEGER NOT NULL DEFAULT 0,
                detector_name TEXT,
                recognizer_name TEXT,
                indexed_at TIMESTAMP,
                FOREIGN KEY(album_id) REFERENCES albums(id) ON DELETE CASCADE
            )
        """)
        state_columns = {row["name"] for row in connection.execute("PRAGMA table_info(album_index_state)").fetchall()}
        if "processed_photo_count" not in state_columns:
            connection.execute("ALTER TABLE album_index_state ADD COLUMN processed_photo_count INTEGER NOT NULL DEFAULT 0")


def album_folder_name(album_id: str, album_name: str) -> str:
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", album_name.strip()).strip("_").lower()
    safe_name = (safe_name or "album")[:40]
    return f"{safe_name}_{album_id[:8]}"


def album_paths(album_id: str, create: bool = True) -> dict[str, Path]:
    with get_connection() as connection:
        album = connection.execute(
            "SELECT name FROM albums WHERE id = ?", (album_id,)
        ).fetchone()
    if not album:
        raise HTTPException(404, "Album not found.")

    root = ALBUM_DATA_DIR / album_folder_name(album_id, album["name"])
    paths = {
        "root": root,
        "photos": root / "photos",
        "embeddings": root / "embeddings",
        "embedding_db": root / "embeddings" / "embeddings.sqlite3",
        "faiss": root / "faiss",
        "index": root / "faiss" / "index.faiss",
    }
    if create:
        for key in ("photos", "embeddings", "faiss"):
            paths[key].mkdir(parents=True, exist_ok=True)
    return paths


def get_embedding_connection(embedding_db_path: Path):
    connection = sqlite3.connect(embedding_db_path)
    connection.row_factory = sqlite3.Row
    return connection


@contextmanager
def embedding_connection(embedding_db_path: Path):
    """Commit/rollback and always close an album SQLite connection."""
    connection = get_embedding_connection(embedding_db_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_embedding_database(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with embedding_connection(path) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS face_embeddings (
                id INTEGER PRIMARY KEY,
                photo_id TEXT NOT NULL,
                embedding BLOB NOT NULL,
                bbox_json TEXT NOT NULL,
                confidence REAL NOT NULL,
                detector_name TEXT NOT NULL,
                recognizer_name TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_album_face_photo
            ON face_embeddings(photo_id)
        """)


def migrate_existing_album_data():
    """Move existing album files and copy existing embeddings/indexes into album folders.

    This migration is idempotent. Legacy photos and FAISS files are retained where
    practical as a safety copy; the old global embedding table is dropped only after
    its rows have been copied into the per-album SQLite databases.
    """
    with get_connection() as connection:
        albums = connection.execute("SELECT id, name FROM albums").fetchall()
        legacy_embedding_table = connection.execute("""
            SELECT 1 FROM sqlite_master
            WHERE type='table' AND name='face_embeddings'
        """).fetchone()

    for album in albums:
        album_id = album["id"]
        paths = album_paths(album_id)

        old_photos = LEGACY_STORAGE_DIR / album_id
        if old_photos.is_dir():
            for old_file in old_photos.iterdir():
                if old_file.is_file():
                    destination = paths["photos"] / old_file.name
                    if not destination.exists():
                        shutil.move(str(old_file), str(destination))
            try:
                old_photos.rmdir()
            except OSError:
                pass

        old_index = LEGACY_INDEX_DIR / f"{album_id}.faiss"
        if old_index.is_file() and not paths["index"].is_file():
            shutil.copy2(old_index, paths["index"])

        initialize_embedding_database(paths["embedding_db"])
        if legacy_embedding_table:
            with get_connection() as catalog, get_embedding_connection(paths["embedding_db"]) as target:
                rows = catalog.execute("""
                    SELECT id, photo_id, embedding, bbox_json, confidence,
                           detector_name, recognizer_name, created_at
                    FROM face_embeddings
                    WHERE album_id = ?
                    ORDER BY id
                """, (album_id,))
                while True:
                    batch = rows.fetchmany(1000)
                    if not batch:
                        break
                    target.executemany("""
                        INSERT OR IGNORE INTO face_embeddings(
                            id, photo_id, embedding, bbox_json, confidence,
                            detector_name, recognizer_name, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, [
                        (
                            row["id"], row["photo_id"], row["embedding"],
                            row["bbox_json"], row["confidence"],
                            row["detector_name"], row["recognizer_name"],
                            row["created_at"],
                        )
                        for row in batch
                    ])

    # Once every legacy embedding has been copied, remove the old global table.
    # The album-specific SQLite files now own the canonical embedding records.
    if legacy_embedding_table:
        migration_verified = True
        with get_connection() as catalog:
            legacy_count = catalog.execute(
                "SELECT COUNT(*) FROM face_embeddings"
            ).fetchone()[0]
            for album in albums:
                expected = catalog.execute(
                    "SELECT COUNT(*) FROM face_embeddings WHERE album_id = ?",
                    (album["id"],),
                ).fetchone()[0]
                paths = album_paths(album["id"])
                initialize_embedding_database(paths["embedding_db"])
                with embedding_connection(paths["embedding_db"]) as target:
                    actual = target.execute(
                        "SELECT COUNT(*) FROM face_embeddings"
                    ).fetchone()[0]
                if actual < expected:
                    migration_verified = False
                    break
        if migration_verified:
            with get_connection() as connection:
                connection.execute("DROP TABLE IF EXISTS face_embeddings")


initialize_database()

def initialize_sightradar_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS sightradar_album_state (
                album_id TEXT PRIMARY KEY,
                collection_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'not_indexed',
                photo_count INTEGER NOT NULL DEFAULT 0,
                processed_photo_count INTEGER NOT NULL DEFAULT 0,
                face_count INTEGER NOT NULL DEFAULT 0,
                elapsed_seconds REAL NOT NULL DEFAULT 0,
                indexed_at TIMESTAMP,
                last_error TEXT,
                FOREIGN KEY(album_id) REFERENCES albums(id) ON DELETE CASCADE
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS sightradar_indexed_photos (
                album_id TEXT NOT NULL,
                photo_id TEXT NOT NULL,
                detected_face_count INTEGER NOT NULL DEFAULT 0,
                indexed_face_count INTEGER NOT NULL DEFAULT 0,
                elapsed_seconds REAL NOT NULL DEFAULT 0,
                indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(album_id, photo_id),
                FOREIGN KEY(album_id) REFERENCES albums(id) ON DELETE CASCADE
            )
        """)

initialize_sightradar_database()
migrate_existing_album_data()

# The public URL points into the album's own folder under database/albums.
app.mount("/storage", StaticFiles(directory=str(ALBUM_DATA_DIR)), name="storage")


def photo_url(album_id: str, filename: str) -> str:
    paths = album_paths(album_id, create=False)
    return f"/storage/{paths['root'].name}/photos/{filename}"


def album_response(row):
    return {
        "id": row["id"],
        "name": row["name"],
        "description": row["description"],
        "created_at": row["created_at"],
    }


def set_index_stale(album_id: str):
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO album_index_state(album_id, status)
            VALUES (?, 'stale')
            ON CONFLICT(album_id) DO UPDATE SET status='stale'
        """, (album_id,))


def index_file(album_id: str) -> Path:
    return album_paths(album_id)["index"]


def _read_photo_image(photo, photos_dir: Path):
    """Read one photo and return its decode duration for indexing metrics."""
    started = time.perf_counter()
    image = cv2.imread(str(photos_dir / photo["filename"]))
    return image, time.perf_counter() - started


def iter_preloaded_photos(photos, photos_dir: Path, workers: int = 2, queue_size: int = 4):
    """Yield photos in original order while decoding a bounded number ahead."""
    worker_count = max(1, int(workers))
    max_pending = max(worker_count, int(queue_size))
    photo_iter = iter(photos)
    pending = deque()

    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="photo-loader") as executor:
        for _ in range(max_pending):
            try:
                photo = next(photo_iter)
            except StopIteration:
                break
            pending.append((photo, executor.submit(_read_photo_image, photo, photos_dir)))

        while pending:
            photo, future = pending.popleft()
            result = future.result()
            try:
                next_photo = next(photo_iter)
            except StopIteration:
                next_photo = None
            if next_photo is not None:
                pending.append((
                    next_photo,
                    executor.submit(_read_photo_image, next_photo, photos_dir),
                ))
            yield photo, result


def build_album_index(album_id: str):
    paths = album_paths(album_id)
    with get_connection() as connection:
        album = connection.execute(
            "SELECT id FROM albums WHERE id = ?", (album_id,)
        ).fetchone()
        if not album:
            raise HTTPException(404, "Album not found.")
        photos = connection.execute(
            "SELECT id, filename FROM photos WHERE album_id = ? ORDER BY created_at",
            (album_id,),
        ).fetchall()

    # Build into a separate SQLite file so an interrupted re-index never
    # destroys the album's currently usable embeddings.
    working_embedding_db = paths["embedding_db"].with_name("embeddings.build.sqlite3")
    if working_embedding_db.exists():
        working_embedding_db.unlink()
    initialize_embedding_database(working_embedding_db)
    temp_path = paths["index"].with_suffix(".faiss.tmp")

    detector = recognizer = None
    inserted = 0
    try:
        detector, recognizer = get_active_models()

        with get_connection() as connection:
            connection.execute("""
                INSERT INTO album_index_state(
                    album_id, status, face_count, photo_count, processed_photo_count,
                    detector_name, recognizer_name, indexed_at
                )
                VALUES (?, 'indexing', 0, ?, 0, ?, ?, NULL)
                ON CONFLICT(album_id) DO UPDATE SET
                    status='indexing', face_count=0, photo_count=excluded.photo_count,
                    processed_photo_count=0,
                    detector_name=excluded.detector_name,
                    recognizer_name=excluded.recognizer_name, indexed_at=NULL
            """, (album_id, len(photos), ACTIVE_FACE_DETECTOR, ACTIVE_FACE_RECOGNIZER))

        processed_photos = 0
        embedding_buffer = []
        pending_faces = []
        pending_metadata = []
        stage_seconds = {
            "image_read": 0.0,
            "face_detection": 0.0,
            "embedding_preprocess_and_inference": 0.0,
            "sqlite_writes": 0.0,
            "faiss_build": 0.0,
            "publish": 0.0,
        }
        indexing_started = time.perf_counter()
        inference_batch_size = max(
            1, min(int(os.getenv("FACE_EMBEDDING_BATCH_SIZE", "32")), 128)
        )
        print(
            "[INDEXING CONFIG] "
            f"Detector: {ACTIVE_FACE_DETECTOR} "
            f"({DETECTOR_REGISTRY.get(ACTIVE_FACE_DETECTOR, {}).get('model', 'unknown')}) | "
            f"Recognizer: {ACTIVE_FACE_RECOGNIZER} | "
            "ONNX Runtime provider: CPUExecutionProvider | "
            f"Face embedding batch size: {inference_batch_size}"
        )
        embedding_insert_sql = """
            INSERT INTO face_embeddings(
                photo_id, embedding, bbox_json, confidence,
                detector_name, recognizer_name
            ) VALUES (?, ?, ?, ?, ?, ?)
        """

        def flush_face_batch():
            nonlocal inserted
            if not pending_faces:
                return

            embedding_started = time.perf_counter()
            embeddings = recognizer.get_embeddings(pending_faces)
            stage_seconds["embedding_preprocess_and_inference"] += time.perf_counter() - embedding_started
            for metadata, embedding in zip(pending_metadata, embeddings):
                photo_id, bbox, confidence = metadata
                embedding_buffer.append((
                    photo_id,
                    embedding.astype(np.float32).tobytes(),
                    str(bbox),
                    confidence,
                    ACTIVE_FACE_DETECTOR,
                    ACTIVE_FACE_RECOGNIZER,
                ))

            pending_faces.clear()
            pending_metadata.clear()

        loader_workers = max(1, min(int(os.getenv("IMAGE_LOAD_WORKERS", "2")), 4))
        loader_queue_size = max(loader_workers, min(int(os.getenv("IMAGE_LOAD_QUEUE_SIZE", "4")), 8))
        print(
            f"[INDEXING CONFIG] Image loader workers={loader_workers} | "
            f"prefetch queue={loader_queue_size}"
        )

        for photo, (image, read_seconds) in iter_preloaded_photos(
            photos,
            paths["photos"],
            workers=loader_workers,
            queue_size=loader_queue_size,
        ):
            stage_seconds["image_read"] += read_seconds
            detect_started = time.perf_counter()
            detections = detector.detect(image) if image is not None else []
            stage_seconds["face_detection"] += time.perf_counter() - detect_started

            for detection in detections:
                if detection.landmarks is not None:
                    pending_faces.append((image, detection.landmarks))
                else:
                    pending_faces.append((
                        recognizer.crop_face(image, detection.bbox),
                        None,
                    ))

                pending_metadata.append((
                    photo["id"],
                    [float(value) for value in detection.bbox],
                    float(detection.confidence),
                ))

            if len(pending_faces) >= inference_batch_size:
                flush_face_batch()

            processed_photos += 1
            # Flush partial face batches and commit once per five photos so
            # progress remains useful without opening SQLite for every face.
            if processed_photos % 5 == 0 or processed_photos == len(photos):
                flush_face_batch()
                if embedding_buffer:
                    sqlite_started = time.perf_counter()
                    with embedding_connection(working_embedding_db) as connection:
                        connection.executemany(embedding_insert_sql, embedding_buffer)
                    stage_seconds["sqlite_writes"] += time.perf_counter() - sqlite_started
                    inserted += len(embedding_buffer)
                    embedding_buffer.clear()

                with get_connection() as connection:
                    connection.execute(
                        "UPDATE album_index_state SET processed_photo_count = ?, face_count = ? WHERE album_id = ?",
                        (processed_photos, inserted, album_id),
                    )

        faiss_started = time.perf_counter()
        base = faiss.IndexFlatIP(EMBEDDING_DIM)
        index = faiss.IndexIDMap2(base)
        with embedding_connection(working_embedding_db) as connection:
            cursor = connection.execute(
                "SELECT id, embedding FROM face_embeddings ORDER BY id"
            )
            while True:
                batch = cursor.fetchmany(1024)
                if not batch:
                    break
                vectors = np.vstack([
                    np.frombuffer(row["embedding"], dtype=np.float32).copy()
                    for row in batch
                ]).astype(np.float32)
                faiss.normalize_L2(vectors)
                ids = np.asarray([row["id"] for row in batch], dtype=np.int64)
                index.add_with_ids(vectors, ids)
                del vectors, ids, batch

        faiss.write_index(index, str(temp_path))
        stage_seconds["faiss_build"] += time.perf_counter() - faiss_started
        publish_started = time.perf_counter()
        # Publish the new embedding database and FAISS index only after the
        # complete replacement has been built successfully.
        working_embedding_db.replace(paths["embedding_db"])
        temp_path.replace(paths["index"])
        stage_seconds["publish"] += time.perf_counter() - publish_started
        del index, base

        with get_connection() as connection:
            connection.execute("""
                INSERT INTO album_index_state(
                    album_id, status, face_count, photo_count, processed_photo_count,
                    detector_name, recognizer_name, indexed_at
                )
                VALUES (?, 'ready', ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(album_id) DO UPDATE SET
                    status='ready', face_count=excluded.face_count,
                    photo_count=excluded.photo_count,
                    processed_photo_count=excluded.processed_photo_count,
                    detector_name=excluded.detector_name,
                    recognizer_name=excluded.recognizer_name,
                    indexed_at=CURRENT_TIMESTAMP
            """, (album_id, inserted, len(photos), processed_photos, ACTIVE_FACE_DETECTOR, ACTIVE_FACE_RECOGNIZER))

        total_seconds = time.perf_counter() - indexing_started
        print("[INDEXING PERFORMANCE] " + " | ".join(
            f"{name}: {seconds:.2f}s" for name, seconds in stage_seconds.items()
        ))
        print(
            f"[INDEXING PERFORMANCE] total: {total_seconds:.2f}s | "
            f"photos: {len(photos)} | faces: {inserted} | "
            f"photos/sec: {len(photos) / total_seconds:.2f}" if total_seconds > 0
            else "[INDEXING PERFORMANCE] total: 0.00s"
        )
        return {
            "album_id": album_id,
            "status": "ready",
            "photos_indexed": len(photos),
            "faces_indexed": inserted,
            "storage": {
                "photos": str(paths["photos"]),
                "embeddings": str(paths["embedding_db"]),
                "faiss": str(paths["index"]),
            },
        }
    except Exception:
        with get_connection() as connection:
            connection.execute("""
                INSERT INTO album_index_state(album_id, status)
                VALUES (?, 'failed')
                ON CONFLICT(album_id) DO UPDATE SET status='failed'
            """, (album_id,))
        raise
    finally:
        detector = None
        recognizer = None
        # SQLite connections are explicitly closed by embedding_connection().
        # Never let a Windows file-lock cleanup error hide the original indexing
        # exception; an orphaned staging file is safe and is replaced next run.
        for temporary_path in (working_embedding_db, temp_path):
            try:
                if temporary_path.exists():
                    temporary_path.unlink()
            except OSError:
                pass
        gc.collect()


@app.get("/api/models")
def get_model_preferences():
    detector_dir = BASE_DIR / "models" / "detectors"
    recognizer_dir = BASE_DIR / "models" / "recognizers"
    return {
        "detector": ACTIVE_FACE_DETECTOR,
        "recognizer": ACTIVE_FACE_RECOGNIZER,
        "detectors": [
            {"id": key, "label": key.replace("_", " ").upper(), "installed": (detector_dir / value["file"]).is_file()}
            for key, value in DETECTOR_REGISTRY.items()
        ],
        "recognizers": [
            {"id": key, "label": key.replace("_", " ").upper(), "installed": (recognizer_dir / value["file"]).is_file()}
            for key, value in RECOGNIZER_REGISTRY.items()
        ],
    }


@app.post("/api/models/preferences")
def save_model_preferences(payload: dict):
    global ACTIVE_FACE_DETECTOR, ACTIVE_FACE_RECOGNIZER
    detector_name = payload.get("detector")
    recognizer_name = payload.get("recognizer")
    if detector_name not in DETECTOR_REGISTRY or recognizer_name not in RECOGNIZER_REGISTRY:
        raise HTTPException(400, "Select a supported detector and recognizer.")
    detector_path = BASE_DIR / "models" / "detectors" / DETECTOR_REGISTRY[detector_name]["file"]
    recognizer_path = BASE_DIR / "models" / "recognizers" / RECOGNIZER_REGISTRY[recognizer_name]["file"]
    missing = [str(path.name) for path in (detector_path, recognizer_path) if not path.is_file()]
    if missing:
        raise HTTPException(409, {"message": "Selected model files are not installed.", "missing": missing})
    with get_connection() as connection:
        running = connection.execute("SELECT COUNT(*) AS count FROM album_index_state WHERE status='indexing'").fetchone()["count"]
    if running:
        raise HTTPException(409, "Wait for album indexing to finish before changing models.")
    ACTIVE_FACE_DETECTOR = detector_name
    ACTIVE_FACE_RECOGNIZER = recognizer_name
    MODEL_PREFERENCES_PATH.write_text(
        json.dumps({"detector": detector_name, "recognizer": recognizer_name}, indent=2),
        encoding="utf-8",
    )
    return {"status": "saved", "detector": ACTIVE_FACE_DETECTOR, "recognizer": ACTIVE_FACE_RECOGNIZER,
            "message": "Preferences saved. Re-index albums before searching with the new models."}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "album-api",
        "indexing": "per-album-sqlite+faiss",
        "storage": str(ALBUM_DATA_DIR),
    }


@app.get("/api/albums")
def list_albums():
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT a.*, COUNT(p.id) AS photo_count
            FROM albums a
            LEFT JOIN photos p ON p.album_id = a.id
            GROUP BY a.id
            ORDER BY a.created_at DESC
        """).fetchall()
    return [{**album_response(row), "photos": row["photo_count"]} for row in rows]


@app.post("/api/albums")
def create_album(name: str = Form(...), description: str = Form("")):
    name = name.strip()
    if not name:
        raise HTTPException(400, "Album name is required.")
    if len(name) > 60:
        raise HTTPException(400, "Album name must be 60 characters or fewer.")

    album_id = str(uuid.uuid4())
    with get_connection() as connection:
        connection.execute(
            "INSERT INTO albums(id, name, description) VALUES (?, ?, ?)",
            (album_id, name, description.strip()),
        )

    paths = album_paths(album_id)
    initialize_embedding_database(paths["embedding_db"])
    return {
        "id": album_id,
        "name": name,
        "description": description.strip(),
        "photos": 0,
    }


@app.delete("/api/albums/{album_id}")
def delete_album(album_id: str):
    """Permanently delete one album and every file/index/embedding owned by it.

    No recycle bin, archive, or backup is created. Other albums are untouched.
    """
    paths = album_paths(album_id, create=False)

    with get_connection() as connection:
        album = connection.execute(
            "SELECT id FROM albums WHERE id = ?", (album_id,)
        ).fetchone()
        if not album:
            raise HTTPException(404, "Album not found.")

        # Clean up a legacy global embedding table if an older installation
        # still has it. New installations keep embeddings in the album folder.
        legacy_table = connection.execute("""
            SELECT 1 FROM sqlite_master
            WHERE type='table' AND name='face_embeddings'
        """).fetchone()
        if legacy_table:
            connection.execute(
                "DELETE FROM face_embeddings WHERE album_id = ?", (album_id,)
            )

        # Cascades remove the album's photo metadata and index-state rows.
        connection.execute("DELETE FROM albums WHERE id = ?", (album_id,))

    # Permanently remove photos, per-album embeddings SQLite DB, and FAISS.
    if paths["root"].exists():
        shutil.rmtree(paths["root"])

    # Also remove any files left in pre-migration storage locations.
    old_photos = LEGACY_STORAGE_DIR / album_id
    old_index = LEGACY_INDEX_DIR / f"{album_id}.faiss"
    if old_photos.exists():
        shutil.rmtree(old_photos)
    if old_index.exists():
        old_index.unlink()

    return {
        "message": "Album and all associated data permanently deleted.",
        "deleted": ["photos", "embeddings", "faiss_index", "database_records"],
        "backup_created": False,
    }


@app.get("/api/albums/{album_id}/photos")
def list_photos(album_id: str):
    with get_connection() as connection:
        if not connection.execute(
            "SELECT id FROM albums WHERE id = ?", (album_id,)
        ).fetchone():
            raise HTTPException(404, "Album not found.")
        rows = connection.execute(
            "SELECT * FROM photos WHERE album_id = ? ORDER BY created_at DESC",
            (album_id,),
        ).fetchall()

    return [
        {
            "id": row["id"],
            "name": row["original_name"],
            "url": photo_url(album_id, row["filename"]),
        }
        for row in rows
    ]


@app.post("/api/albums/{album_id}/photos")
async def upload_photos(album_id: str, files: list[UploadFile] = File(...)):
    paths = album_paths(album_id)
    uploaded = []

    for upload in files:
        contents = await upload.read()
        if not contents:
            continue
        if len(contents) > MAX_UPLOAD_SIZE:
            raise HTTPException(413, f"{upload.filename} exceeds the 25 MB upload limit.")

        extension = Path(upload.filename or "").suffix.lower()
        if extension not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            raise HTTPException(400, f"Unsupported image extension: {extension}")

        try:
            image = Image.open(io.BytesIO(contents))
            image.verify()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, f"{upload.filename} is not a valid image.")

        photo_id = str(uuid.uuid4())
        filename = f"{photo_id}{extension}"
        (paths["photos"] / filename).write_bytes(contents)

        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO photos(id, album_id, filename, original_name)
                VALUES (?, ?, ?, ?)
                """,
                (photo_id, album_id, filename, upload.filename or filename),
            )

        uploaded.append({
            "id": photo_id,
            "name": upload.filename or filename,
            "url": photo_url(album_id, filename),
        })

    if uploaded:
        set_index_stale(album_id)

    return {"uploaded": len(uploaded), "photos": uploaded}


@app.delete("/api/albums/{album_id}/photos/{photo_id}")
def delete_photo(album_id: str, photo_id: str):
    paths = album_paths(album_id)
    with get_connection() as connection:
        photo = connection.execute(
            "SELECT filename FROM photos WHERE id = ? AND album_id = ?",
            (photo_id, album_id),
        ).fetchone()
        if not photo:
            raise HTTPException(404, "Photo not found.")
        connection.execute(
            "DELETE FROM photos WHERE id = ? AND album_id = ?",
            (photo_id, album_id),
        )

    image_path = paths["photos"] / photo["filename"]
    if image_path.exists():
        image_path.unlink()
    set_index_stale(album_id)
    return {"message": "Photo deleted."}


@app.post("/api/albums/{album_id}/index")
def index_album(album_id: str):
    return build_album_index(album_id)


@app.get("/api/albums/{album_id}/index-status")
def get_index_status(album_id: str):
    paths = album_paths(album_id)
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM album_index_state WHERE album_id = ?", (album_id,)
        ).fetchone()
        photo_count = connection.execute(
            "SELECT COUNT(*) FROM photos WHERE album_id = ?", (album_id,)
        ).fetchone()[0]

    initialize_embedding_database(paths["embedding_db"])
    with embedding_connection(paths["embedding_db"]) as connection:
        face_count = connection.execute(
            "SELECT COUNT(*) FROM face_embeddings"
        ).fetchone()[0]

    status = row["status"] if row else "not_indexed"
    if status == "ready" and not paths["index"].is_file():
        status = "stale"

    return {
        "album_id": album_id,
        "status": status,
        "photos": photo_count,
        "processed_photos": row["processed_photo_count"] if row and "processed_photo_count" in row.keys() else (photo_count if status == "ready" else 0),
        "faces": face_count,
        "indexed_at": row["indexed_at"] if row else None,
        "detector": row["detector_name"] if row else None,
        "recognizer": row["recognizer_name"] if row else None,
        "storage": {
            "album": str(paths["root"]),
            "photos": str(paths["photos"]),
            "embeddings": str(paths["embedding_db"]),
            "faiss": str(paths["index"]),
        },
    }


@app.post("/api/albums/{album_id}/search")
async def search_album(
    album_id: str,
    reference: UploadFile = File(...),
    limit: int = 100,
):
    paths = album_paths(album_id)
    if not paths["index"].is_file():
        raise HTTPException(409, "This album has not been indexed. Run initial indexing first.")

    with get_connection() as connection:
        album = connection.execute(
            "SELECT id FROM albums WHERE id = ?", (album_id,)
        ).fetchone()
        state = connection.execute(
            """
            SELECT status, detector_name, recognizer_name
            FROM album_index_state WHERE album_id = ?
            """,
            (album_id,),
        ).fetchone()

    if not album:
        raise HTTPException(404, "Album not found.")
    if not state or state["status"] != "ready":
        raise HTTPException(409, "Album index is stale. Re-index the album before searching.")
    if state["detector_name"] != ACTIVE_FACE_DETECTOR or state["recognizer_name"] != ACTIVE_FACE_RECOGNIZER:
        raise HTTPException(409, "The selected face models differ from the index. Re-index this album.")

    contents = await reference.read()
    if not contents or len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(400, "Reference image is empty or exceeds 25 MB.")
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Reference file is not a valid image.")

    detector = recognizer = index = None
    try:
        detector, recognizer = get_active_models()
        detections = detector.detect(image)
        if not detections:
            raise HTTPException(422, "No face was detected in the reference image.")

        target = max(
            detections,
            key=lambda detection: (
                (detection.bbox[2] - detection.bbox[0])
                * (detection.bbox[3] - detection.bbox[1])
            ),
        )
        query = recognizer.get_embedding_from_detection(image, target)
        query = query.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(query)

        index = faiss.read_index(str(paths["index"]))
        if index.ntotal == 0:
            return {
                "album_id": album_id,
                "matches": [],
                "message": "No indexed faces in this album.",
            }

        # Search every indexed face, not just the top 100/500 face vectors.
        # A photo can otherwise be omitted when its best face ranks below the
        # face-level limit, even though it is a valid photo-level match.
        k = index.ntotal
        scores, ids = index.search(query, k)
        valid = [(int(face_id), float(score)) for face_id, score in zip(ids[0], scores[0]) if face_id >= 0]
        if not valid:
            return {"album_id": album_id, "matches": []}

        score_by_id = dict(valid)

        # Read the album's face rows in one query. Avoid SQLite's bound-variable
        # limit, which can be exceeded for albums containing many detected faces.
        with embedding_connection(paths["embedding_db"]) as connection:
            face_rows = connection.execute("""
                SELECT id AS face_id, photo_id, confidence
                FROM face_embeddings
            """).fetchall()

        with get_connection() as connection:
            photo_rows = connection.execute(
                """
                SELECT id, filename, original_name
                FROM photos
                WHERE album_id = ?
                """,
                (album_id,),
            ).fetchall()

        photos_by_id = {row["id"]: row for row in photo_rows}
        threshold = float(SIMILARITY_THRESHOLD)
        best_by_photo = {}

        for row in face_rows:
            score = score_by_id.get(row["face_id"], -1.0)
            photo = photos_by_id.get(row["photo_id"])
            if photo is None:
                continue
            current = best_by_photo.get(row["photo_id"])
            if current is None or score > current["similarity"]:
                best_by_photo[row["photo_id"]] = {
                    "photo_id": row["photo_id"],
                    "name": photo["original_name"],
                    "url": photo_url(album_id, photo["filename"]),
                    "similarity": score,
                    "face_confidence": row["confidence"],
                }

        ranked_photos = sorted(
            best_by_photo.values(),
            key=lambda item: item["similarity"],
            reverse=True,
        )
        matches = [
            item for item in ranked_photos if item["similarity"] >= threshold
        ][:max(1, min(int(limit), 500))]

        # Numerical-only diagnostics: photo metadata belongs to the central
        # album database, not the per-album embeddings database.
        indexed_photo_count = len({row["photo_id"] for row in face_rows})
        photos_with_faces = {row["photo_id"] for row in face_rows}
        zero_face_rows = sum(
            1 for photo in photo_rows if photo["id"] not in photos_with_faces
        )

        below_threshold = [
            {
                "photo_id": item["photo_id"],
                "name": item["name"],
                "similarity": item["similarity"],
                "face_confidence": item["face_confidence"],
                "reason": "below_similarity_threshold",
            }
            for item in ranked_photos
            if item["similarity"] < threshold
        ][:20]

        return {
            "album_id": album_id,
            "matches": matches,
            "similarity_threshold": threshold,
            "diagnostics": {
                "reference_faces_detected": len(detections),
                "selected_reference_face": {
                    "bbox": [float(value) for value in target.bbox],
                    "detector_confidence": float(target.confidence),
                    "landmarks_available": target.landmarks is not None,
                },
                "indexed_face_count": int(index.ntotal),
                "photos_with_indexed_faces": int(indexed_photo_count),
                "photos_with_no_detected_faces": int(zero_face_rows),
                "photos_scored": len(ranked_photos),
                "photos_above_threshold": len([
                    item for item in ranked_photos if item["similarity"] >= threshold
                ]),
                "top_below_threshold": below_threshold,
            },
            "note": "Diagnostics contain numerical metadata only. Similarities are cosine scores; threshold is provisional.",
        }
    finally:
        detector = None
        recognizer = None
        index = None
        gc.collect()


def _sightradar_state(album_id: str):
    with get_connection() as connection:
        state = connection.execute(
            "SELECT * FROM sightradar_album_state WHERE album_id = ?", (album_id,)
        ).fetchone()
        total = connection.execute(
            "SELECT COUNT(*) FROM photos WHERE album_id = ?", (album_id,)
        ).fetchone()[0]
        processed = connection.execute(
            "SELECT COUNT(*) FROM sightradar_indexed_photos WHERE album_id = ?", (album_id,)
        ).fetchone()[0]
        faces = connection.execute(
            "SELECT COALESCE(SUM(indexed_face_count), 0) FROM sightradar_indexed_photos WHERE album_id = ?",
            (album_id,),
        ).fetchone()[0]
    return {
        "album_id": album_id,
        "provider": "sightradar",
        "collection_id": state["collection_id"] if state else SightRadarClient.collection_id(album_id),
        "status": state["status"] if state else "not_indexed",
        "photos": total,
        "processed_photos": processed,
        "faces_indexed": int(faces),
        "elapsed_seconds": float(state["elapsed_seconds"]) if state else 0.0,
        "indexed_at": state["indexed_at"] if state else None,
        "last_error": state["last_error"] if state else None,
    }


@app.get("/api/albums/{album_id}/sightradar/index-status")
def get_sightradar_index_status(album_id: str):
    album_paths(album_id, create=False)
    result = _sightradar_state(album_id)
    if result["status"] == "ready" and result["processed_photos"] < result["photos"]:
        result["status"] = "stale"
    return result


@app.post("/api/albums/{album_id}/sightradar/index")
def index_album_sightradar(album_id: str):
    overall_started = time.perf_counter()

    def format_elapsed(seconds: float) -> str:
        total_seconds = max(0, int(seconds))
        minutes, seconds_part = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return f"{hours}h {minutes:02d}m {seconds_part:02d}s"
        return f"{minutes}m {seconds_part:02d}s"

    print(f"[SIGHTRADAR] Indexing process started for album {album_id}.")
    paths = album_paths(album_id)
    client = SightRadarClient()
    collection_id = client.collection_id(album_id)
    with get_connection() as connection:
        photos = connection.execute(
            "SELECT id, filename, original_name FROM photos WHERE album_id = ? ORDER BY created_at",
            (album_id,),
        ).fetchall()
        existing = {
            row["photo_id"] for row in connection.execute(
                "SELECT photo_id FROM sightradar_indexed_photos WHERE album_id = ?", (album_id,)
            ).fetchall()
        }
        connection.execute("""
            INSERT INTO sightradar_album_state(album_id, collection_id, status, photo_count, last_error)
            VALUES (?, ?, 'indexing', ?, NULL)
            ON CONFLICT(album_id) DO UPDATE SET
                collection_id=excluded.collection_id, status='indexing',
                photo_count=excluded.photo_count, last_error=NULL
        """, (album_id, collection_id, len(photos)))

    indexing_started = time.perf_counter()
    indexed_now = 0
    failed = []

    # Keep cloud uploads concurrent but bounded to avoid overwhelming the API,
    # local disk, or network connection. Override with SIGHTRADAR_INDEX_WORKERS.
    try:
        worker_count = int(os.getenv("SIGHTRADAR_INDEX_WORKERS", "3"))
    except ValueError:
        worker_count = 3
    worker_count = max(1, min(worker_count, 5))

    pending_photos = [photo for photo in photos if photo["id"] not in existing]

    def upload_photo(photo):
        image_path = paths["photos"] / photo["filename"]
        if not image_path.is_file():
            raise RuntimeError("Local photo file is missing.")
        photo_started = time.perf_counter()
        payload = client.index_photo(
            collection_id, photo["id"], image_path.read_bytes(), photo["filename"]
        )
        return payload, time.perf_counter() - photo_started

    print(
        f"[SIGHTRADAR] Upload/index stage started: {len(pending_photos)} new photos, "
        f"{len(existing)} already indexed, {worker_count} workers."
    )
    if not pending_photos:
        print("[SIGHTRADAR] No new photos to index; checking final status.")

    with ThreadPoolExecutor(
        max_workers=worker_count, thread_name_prefix="sightradar-index"
    ) as executor:
        future_to_photo = {
            executor.submit(upload_photo, photo): photo
            for photo in pending_photos
        }

        for future in as_completed(future_to_photo):
            photo = future_to_photo[future]
            try:
                payload, elapsed = future.result()
                detected = int(
                    payload.get("detected_face_count", payload.get("indexed", 0)) or 0
                )
                indexed_faces = int(payload.get("indexed", 0) or 0)
                with get_connection() as connection:
                    connection.execute("""
                        INSERT OR REPLACE INTO sightradar_indexed_photos(
                            album_id, photo_id, detected_face_count,
                            indexed_face_count, elapsed_seconds
                        ) VALUES (?, ?, ?, ?, ?)
                    """, (album_id, photo["id"], detected, indexed_faces, elapsed))
                indexed_now += 1
                print(
                    f"[SIGHTRADAR] Indexed {photo['original_name']} "
                    f"({indexed_now}/{len(pending_photos)} new photos, "
                    f"{indexed_faces} faces, {elapsed:.2f}s)"
                )
            except Exception as exc:
                failed.append({
                    "photo_id": photo["id"],
                    "name": photo["original_name"],
                    "error": str(exc),
                })
                print(
                    f"[SIGHTRADAR] Failed {photo['original_name']}: {exc}"
                )

            indexing_elapsed = time.perf_counter() - indexing_started
            overall_elapsed = time.perf_counter() - overall_started
            with get_connection() as connection:
                processed = connection.execute(
                    "SELECT COUNT(*) FROM sightradar_indexed_photos WHERE album_id = ?",
                    (album_id,),
                ).fetchone()[0]
                face_total = connection.execute(
                    "SELECT COALESCE(SUM(indexed_face_count), 0) "
                    "FROM sightradar_indexed_photos WHERE album_id = ?",
                    (album_id,),
                ).fetchone()[0]
                connection.execute("""
                    UPDATE sightradar_album_state
                    SET status='indexing', processed_photo_count=?,
                        face_count=?, elapsed_seconds=?
                    WHERE album_id=?
                """, (processed, face_total, indexing_elapsed, album_id))

            completed_new = indexed_now + len(failed)
            remaining_new = max(0, len(pending_photos) - completed_new)
            average_seconds = indexing_elapsed / completed_new if completed_new else 0
            eta_seconds = average_seconds * remaining_new
            print(
                f"[SIGHTRADAR] Progress: {completed_new}/{len(pending_photos)} new photos "
                f"| indexed={indexed_now} failed={len(failed)} "
                f"| indexing elapsed={format_elapsed(indexing_elapsed)} "
                f"| overall elapsed={format_elapsed(overall_elapsed)} "
                f"| estimated remaining={format_elapsed(eta_seconds)}"
            )

    elapsed_total = time.perf_counter() - indexing_started
    overall_elapsed_total = time.perf_counter() - overall_started
    final_state = (
        "failed" if failed and not indexed_now and not existing
        else ("partial" if failed else "ready")
    )
    with get_connection() as connection:
        processed = connection.execute(
            "SELECT COUNT(*) FROM sightradar_indexed_photos WHERE album_id = ?",
            (album_id,),
        ).fetchone()[0]
        face_total = connection.execute(
            "SELECT COALESCE(SUM(indexed_face_count), 0) "
            "FROM sightradar_indexed_photos WHERE album_id = ?",
            (album_id,),
        ).fetchone()[0]
        connection.execute("""
            UPDATE sightradar_album_state
            SET status=?, photo_count=?, processed_photo_count=?, face_count=?,
                elapsed_seconds=?,
                indexed_at=CASE WHEN ?='ready' THEN CURRENT_TIMESTAMP ELSE indexed_at END,
                last_error=?
            WHERE album_id=?
        """, (
            final_state, len(photos), processed, face_total, elapsed_total,
            final_state, "; ".join(item["error"] for item in failed[:3]) or None,
            album_id,
        ))
    print(
        f"[SIGHTRADAR] Indexing stage finished in {format_elapsed(elapsed_total)} "
        f"({elapsed_total / 60:.2f} minutes)."
    )
    print(
        f"[SIGHTRADAR] OVERALL process finished in "
        f"{format_elapsed(overall_elapsed_total)} "
        f"({overall_elapsed_total / 60:.2f} minutes) "
        f"| status={final_state} | indexed={indexed_now} | failed={len(failed)}."
    )

    return {
        **_sightradar_state(album_id),
        "photos_total": len(photos),
        "photos_indexed": processed,
        "photos_newly_indexed": indexed_now,
        "photos_failed": len(failed),
        "failed": failed[:20],
        "elapsed_seconds": round(elapsed_total, 3),
        "overall_elapsed_seconds": round(overall_elapsed_total, 3),
    }


@app.post("/api/albums/{album_id}/sightradar/search")
async def search_album_sightradar(
    album_id: str,
    reference: UploadFile = File(...),
    limit: int = 100,
    threshold: float = 0.42,
):
    paths = album_paths(album_id, create=False)
    state = _sightradar_state(album_id)
    if state["status"] not in {"ready", "partial"} or state["processed_photos"] == 0:
        raise HTTPException(409, "Index this album with SightRadar before searching.")
    if state["processed_photos"] < state["photos"]:
        raise HTTPException(409, "SightRadar indexing is incomplete. Finish indexing before searching.")
    contents = await reference.read()
    if not contents or len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(400, "Reference image is empty or exceeds 25 MB.")
    started = time.perf_counter()
    try:
        client = SightRadarClient()
        payload = client.search(
            state["collection_id"], contents, reference.filename or "reference.jpg",
            threshold=max(0.0, min(float(threshold), 1.0)),
            limit=max(1, min(int(limit), 500)),
        )
    except SightRadarError as exc:
        raise HTTPException(exc.status, exc.detail) from exc

    raw_matches = payload.get("matches") or []
    photo_ids = payload.get("photo_ids") or []
    score_by_photo = {}
    for match in raw_matches:
        if isinstance(match, dict):
            pid = match.get("photo_id") or match.get("photoId") or match.get("id")
            if pid:
                score_by_photo[str(pid)] = match.get("similarity", match.get("score", match.get("confidence")))
    ordered_ids = list(dict.fromkeys([str(pid) for pid in photo_ids] + list(score_by_photo)))
    if not ordered_ids:
        ordered_ids = [
            str(item.get("photo_id") or item.get("photoId") or item.get("id"))
            for item in raw_matches if isinstance(item, dict) and (item.get("photo_id") or item.get("photoId") or item.get("id"))
        ]
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT id, filename, original_name FROM photos WHERE album_id = ?", (album_id,)
        ).fetchall()
    photos_by_id = {row["id"]: row for row in rows}
    matches = []
    for pid in ordered_ids:
        photo = photos_by_id.get(pid)
        if not photo:
            continue
        raw_score = score_by_photo.get(pid)
        try:
            similarity = float(raw_score) if raw_score is not None else None
        except (TypeError, ValueError):
            similarity = None
        matches.append({
            "photo_id": pid,
            "name": photo["original_name"],
            "url": photo_url(album_id, photo["filename"]),
            "similarity": similarity,
        })
    return {
        "album_id": album_id,
        "provider": "sightradar",
        "matches": matches,
        "reason": payload.get("reason"),
        "diagnostics": {
            "photos_scored": len(ordered_ids),
            "photos_returned": len(matches),
            "model_version": payload.get("model_version"),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
