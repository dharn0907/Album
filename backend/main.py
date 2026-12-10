from __future__ import annotations

import gc
import io
import shutil
import sqlite3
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
from services.scrfd_detector import SCRFDDetector
from services.face_recognizer import FaceRecognizer

BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "database"
STORAGE_DIR = BASE_DIR / "storage" / "albums"
INDEX_DIR = BASE_DIR / "storage" / "faiss"
for folder in (DATABASE_DIR, STORAGE_DIR, INDEX_DIR):
    folder.mkdir(parents=True, exist_ok=True)

DB_PATH = DATABASE_DIR / "album.db"
MAX_UPLOAD_SIZE = 25 * 1024 * 1024
EMBEDDING_DIM = 512

app = FastAPI(title="Album Face Search API", version="2.0.0")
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
                id TEXT PRIMARY KEY, name TEXT NOT NULL,
                description TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS photos (
                id TEXT PRIMARY KEY, album_id TEXT NOT NULL,
                filename TEXT NOT NULL, original_name TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(album_id) REFERENCES albums(id) ON DELETE CASCADE
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS face_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                album_id TEXT NOT NULL, photo_id TEXT NOT NULL,
                embedding BLOB NOT NULL, bbox_json TEXT NOT NULL,
                confidence REAL NOT NULL,
                detector_name TEXT NOT NULL, recognizer_name TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(album_id) REFERENCES albums(id) ON DELETE CASCADE,
                FOREIGN KEY(photo_id) REFERENCES photos(id) ON DELETE CASCADE
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_face_embeddings_album
            ON face_embeddings(album_id)
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS album_index_state (
                album_id TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'not_indexed',
                face_count INTEGER NOT NULL DEFAULT 0,
                photo_count INTEGER NOT NULL DEFAULT 0,
                detector_name TEXT, recognizer_name TEXT,
                indexed_at TIMESTAMP,
                FOREIGN KEY(album_id) REFERENCES albums(id) ON DELETE CASCADE
            )
        """)


initialize_database()
app.mount("/storage", StaticFiles(directory=str(STORAGE_DIR)), name="storage")


def album_response(row):
    return {
        "id": row["id"], "name": row["name"],
        "description": row["description"], "created_at": row["created_at"],
    }


def set_index_stale(album_id: str):
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO album_index_state(album_id, status)
            VALUES (?, 'stale')
            ON CONFLICT(album_id) DO UPDATE SET status='stale'
        """, (album_id,))


def index_file(album_id: str) -> Path:
    return INDEX_DIR / f"{album_id}.faiss"


def build_album_index(album_id: str):
    with get_connection() as connection:
        album = connection.execute("SELECT id FROM albums WHERE id=?", (album_id,)).fetchone()
        if not album:
            raise HTTPException(404, "Album not found.")
        photos = connection.execute(
            "SELECT id, filename FROM photos WHERE album_id=? ORDER BY created_at",
            (album_id,),
        ).fetchall()

    detector = recognizer = None
    inserted = 0
    try:
        detector = SCRFDDetector()
        recognizer = FaceRecognizer()
        with get_connection() as connection:
            connection.execute("DELETE FROM face_embeddings WHERE album_id=?", (album_id,))
            connection.execute("""
                INSERT INTO album_index_state(album_id,status,face_count,photo_count,
                    detector_name,recognizer_name,indexed_at)
                VALUES (?,'indexing',0,0,?,?,NULL)
                ON CONFLICT(album_id) DO UPDATE SET status='indexing',
                    face_count=0, photo_count=0, detector_name=excluded.detector_name,
                    recognizer_name=excluded.recognizer_name, indexed_at=NULL
            """, (album_id, FACE_DETECTOR, FACE_RECOGNIZER))

        for photo in photos:
            path = STORAGE_DIR / album_id / photo["filename"]
            image = cv2.imread(str(path))
            if image is None:
                continue
            detections = detector.detect(image)
            rows = []
            for detection in detections:
                embedding = recognizer.get_embedding_from_detection(image, detection)
                rows.append((
                    album_id, photo["id"], embedding.astype(np.float32).tobytes(),
                    str([float(v) for v in detection.bbox]),
                    float(detection.confidence), FACE_DETECTOR, FACE_RECOGNIZER,
                ))
            if rows:
                with get_connection() as connection:
                    connection.executemany("""
                        INSERT INTO face_embeddings(album_id,photo_id,embedding,bbox_json,
                            confidence,detector_name,recognizer_name)
                        VALUES (?,?,?,?,?,?,?)
                    """, rows)
                inserted += len(rows)

        with get_connection() as connection:
            records = connection.execute(
                "SELECT id, embedding FROM face_embeddings WHERE album_id=? ORDER BY id",
                (album_id,),
            ).fetchall()

        if records:
            vectors = np.vstack([
                np.frombuffer(row["embedding"], dtype=np.float32).copy()
                for row in records
            ]).astype(np.float32)
            faiss.normalize_L2(vectors)
            base = faiss.IndexFlatIP(EMBEDDING_DIM)
            index = faiss.IndexIDMap2(base)
            ids = np.asarray([row["id"] for row in records], dtype=np.int64)
            index.add_with_ids(vectors, ids)
            temp_path = index_file(album_id).with_suffix(".faiss.tmp")
            faiss.write_index(index, str(temp_path))
            temp_path.replace(index_file(album_id))
            del vectors, index, base, ids
        else:
            empty = faiss.IndexIDMap2(faiss.IndexFlatIP(EMBEDDING_DIM))
            temp_path = index_file(album_id).with_suffix(".faiss.tmp")
            faiss.write_index(empty, str(temp_path))
            temp_path.replace(index_file(album_id))
            del empty

        with get_connection() as connection:
            connection.execute("""
                INSERT INTO album_index_state(album_id,status,face_count,photo_count,
                    detector_name,recognizer_name,indexed_at)
                VALUES (?,'ready',?,?,?, ?,CURRENT_TIMESTAMP)
                ON CONFLICT(album_id) DO UPDATE SET status='ready',
                    face_count=excluded.face_count, photo_count=excluded.photo_count,
                    detector_name=excluded.detector_name,
                    recognizer_name=excluded.recognizer_name,
                    indexed_at=CURRENT_TIMESTAMP
            """, (album_id, inserted, len(photos), FACE_DETECTOR, FACE_RECOGNIZER))

        return {"album_id": album_id, "status": "ready",
                "photos_indexed": len(photos), "faces_indexed": inserted}
    except Exception:
        with get_connection() as connection:
            connection.execute("""
                INSERT INTO album_index_state(album_id,status)
                VALUES (?,'failed')
                ON CONFLICT(album_id) DO UPDATE SET status='failed'
            """, (album_id,))
        raise
    finally:
        detector = None
        recognizer = None
        gc.collect()


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "album-api", "indexing": "sqlite+faiss"}


@app.get("/api/albums")
def list_albums():
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT a.*, COUNT(p.id) AS photo_count
            FROM albums a LEFT JOIN photos p ON p.album_id=a.id
            GROUP BY a.id ORDER BY a.created_at DESC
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
            "INSERT INTO albums(id,name,description) VALUES(?,?,?)",
            (album_id, name, description.strip()),
        )
    return {"id": album_id, "name": name, "description": description.strip(), "photos": 0}


@app.delete("/api/albums/{album_id}")
def delete_album(album_id: str):
    with get_connection() as connection:
        album = connection.execute("SELECT id FROM albums WHERE id=?", (album_id,)).fetchone()
        if not album:
            raise HTTPException(404, "Album not found.")
        connection.execute("DELETE FROM albums WHERE id=?", (album_id,))
    folder = STORAGE_DIR / album_id
    if folder.exists():
        shutil.rmtree(folder)
    path = index_file(album_id)
    if path.exists():
        path.unlink()
    return {"message": "Album deleted."}


@app.get("/api/albums/{album_id}/photos")
def list_photos(album_id: str):
    with get_connection() as connection:
        if not connection.execute("SELECT id FROM albums WHERE id=?", (album_id,)).fetchone():
            raise HTTPException(404, "Album not found.")
        rows = connection.execute(
            "SELECT * FROM photos WHERE album_id=? ORDER BY created_at DESC", (album_id,)
        ).fetchall()
    return [{"id": row["id"], "name": row["original_name"],
             "url": f"/storage/{album_id}/{row['filename']}"} for row in rows]


@app.post("/api/albums/{album_id}/photos")
async def upload_photos(album_id: str, files: list[UploadFile] = File(...)):
    with get_connection() as connection:
        if not connection.execute("SELECT id FROM albums WHERE id=?", (album_id,)).fetchone():
            raise HTTPException(404, "Album not found.")
    folder = STORAGE_DIR / album_id
    folder.mkdir(parents=True, exist_ok=True)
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
        (folder / filename).write_bytes(contents)
        with get_connection() as connection:
            connection.execute(
                "INSERT INTO photos(id,album_id,filename,original_name) VALUES(?,?,?,?)",
                (photo_id, album_id, filename, upload.filename or filename),
            )
        uploaded.append({"id": photo_id, "name": upload.filename or filename,
                         "url": f"/storage/{album_id}/{filename}"})
    if uploaded:
        set_index_stale(album_id)
    return {"uploaded": len(uploaded), "photos": uploaded}


@app.delete("/api/albums/{album_id}/photos/{photo_id}")
def delete_photo(album_id: str, photo_id: str):
    with get_connection() as connection:
        photo = connection.execute(
            "SELECT filename FROM photos WHERE id=? AND album_id=?", (photo_id, album_id)
        ).fetchone()
        if not photo:
            raise HTTPException(404, "Photo not found.")
        connection.execute("DELETE FROM photos WHERE id=? AND album_id=?", (photo_id, album_id))
    path = STORAGE_DIR / album_id / photo["filename"]
    if path.exists():
        path.unlink()
    set_index_stale(album_id)
    return {"message": "Photo deleted."}


@app.post("/api/albums/{album_id}/index")
def index_album(album_id: str):
    return build_album_index(album_id)


@app.get("/api/albums/{album_id}/index-status")
def get_index_status(album_id: str):
    with get_connection() as connection:
        if not connection.execute("SELECT id FROM albums WHERE id=?", (album_id,)).fetchone():
            raise HTTPException(404, "Album not found.")
        row = connection.execute(
            "SELECT * FROM album_index_state WHERE album_id=?", (album_id,)
        ).fetchone()
        photo_count = connection.execute(
            "SELECT COUNT(*) FROM photos WHERE album_id=?", (album_id,)
        ).fetchone()[0]
        face_count = connection.execute(
            "SELECT COUNT(*) FROM face_embeddings WHERE album_id=?", (album_id,)
        ).fetchone()[0]
    status = row["status"] if row else "not_indexed"
    if status == "ready" and not index_file(album_id).is_file():
        status = "stale"
    return {"album_id": album_id, "status": status, "photos": photo_count,
            "faces": face_count, "indexed_at": row["indexed_at"] if row else None,
            "detector": row["detector_name"] if row else None,
            "recognizer": row["recognizer_name"] if row else None}


@app.post("/api/albums/{album_id}/search")
async def search_album(album_id: str, reference: UploadFile = File(...), limit: int = 100):
    if not index_file(album_id).is_file():
        raise HTTPException(409, "This album has not been indexed. Run initial indexing first.")
    with get_connection() as connection:
        album = connection.execute("SELECT id FROM albums WHERE id=?", (album_id,)).fetchone()
        state = connection.execute(
            "SELECT status,detector_name,recognizer_name FROM album_index_state WHERE album_id=?",
            (album_id,),
        ).fetchone()
    if not album:
        raise HTTPException(404, "Album not found.")
    if not state or state["status"] != "ready":
        raise HTTPException(409, "Album index is stale. Re-index the album before searching.")
    if state["detector_name"] != FACE_DETECTOR or state["recognizer_name"] != FACE_RECOGNIZER:
        raise HTTPException(409, "The selected face models differ from the index. Re-index this album.")
    contents = await reference.read()
    if not contents or len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(400, "Reference image is empty or exceeds 25 MB.")
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Reference file is not a valid image.")

    detector = recognizer = index = None
    try:
        detector = SCRFDDetector()
        recognizer = FaceRecognizer()
        detections = detector.detect(image)
        if not detections:
            raise HTTPException(422, "No face was detected in the reference image.")
        # Use the largest detected face as the search identity.
        target = max(detections, key=lambda d: (d.bbox[2]-d.bbox[0]) * (d.bbox[3]-d.bbox[1]))
        query = recognizer.get_embedding_from_detection(image, target).astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(query)
        index = faiss.read_index(str(index_file(album_id)))
        if index.ntotal == 0:
            return {"album_id": album_id, "matches": [], "message": "No indexed faces in this album."}
        k = max(1, min(int(limit), 500, index.ntotal))
        scores, ids = index.search(query, k)
        face_ids = [int(value) for value in ids[0] if value >= 0]
        if not face_ids:
            return {"album_id": album_id, "matches": []}
        placeholders = ",".join("?" for _ in face_ids)
        with get_connection() as connection:
            rows = connection.execute(f"""
                SELECT f.id AS face_id, f.photo_id, f.confidence, p.filename, p.original_name
                FROM face_embeddings f JOIN photos p ON p.id=f.photo_id
                WHERE f.id IN ({placeholders}) AND f.album_id=?
            """, (*face_ids, album_id)).fetchall()
        score_by_id = {int(fid): float(score) for fid, score in zip(ids[0], scores[0]) if fid >= 0}
        best_by_photo = {}
        for row in rows:
            score = score_by_id.get(row["face_id"], -1.0)
            current = best_by_photo.get(row["photo_id"])
            if current is None or score > current["similarity"]:
                best_by_photo[row["photo_id"]] = {
                    "photo_id": row["photo_id"], "name": row["original_name"],
                    "url": f"/storage/{album_id}/{row['filename']}",
                    "similarity": score, "face_confidence": row["confidence"],
                }
        matches = sorted(best_by_photo.values(), key=lambda item: item["similarity"], reverse=True)
        threshold = float(SIMILARITY_THRESHOLD)
        return {"album_id": album_id, "matches": matches,
                "similarity_threshold": threshold,
                "note": "Similarity threshold is provisional and must be calibrated on representative photos."}
    finally:
        detector = None
        recognizer = None
        index = None
        gc.collect()
