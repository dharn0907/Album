import io
import sqlite3
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "database"
STORAGE_DIR = BASE_DIR / "storage" / "albums"

DATABASE_DIR.mkdir(parents=True, exist_ok=True)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATABASE_DIR / "album.db"
MAX_UPLOAD_SIZE = 25 * 1024 * 1024

app = FastAPI(title="Album Face Search API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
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
                FOREIGN KEY(album_id) REFERENCES albums(id)
                    ON DELETE CASCADE
            )
        """)


initialize_database()

app.mount(
    "/storage",
    StaticFiles(directory=str(STORAGE_DIR)),
    name="storage",
)


def album_response(row):
    return {
        "id": row["id"],
        "name": row["name"],
        "description": row["description"],
        "created_at": row["created_at"],
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "album-api"}


@app.get("/api/albums")
def list_albums():
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT a.*,
                   COUNT(p.id) AS photo_count
            FROM albums a
            LEFT JOIN photos p ON p.album_id = a.id
            GROUP BY a.id
            ORDER BY a.created_at DESC
        """).fetchall()

    return [
        {**album_response(row), "photos": row["photo_count"]}
        for row in rows
    ]


@app.post("/api/albums")
def create_album(
    name: str = Form(...),
    description: str = Form(""),
):
    name = name.strip()

    if not name:
        raise HTTPException(400, "Album name is required.")

    if len(name) > 60:
        raise HTTPException(400, "Album name must be 60 characters or fewer.")

    album_id = str(uuid.uuid4())

    with get_connection() as connection:
        connection.execute(
            "INSERT INTO albums (id, name, description) VALUES (?, ?, ?)",
            (album_id, name, description.strip()),
        )

    return {
        "id": album_id,
        "name": name,
        "description": description.strip(),
        "photos": 0,
    }


@app.delete("/api/albums/{album_id}")
def delete_album(album_id: str):
    with get_connection() as connection:
        album = connection.execute(
            "SELECT id FROM albums WHERE id = ?",
            (album_id,),
        ).fetchone()

        if not album:
            raise HTTPException(404, "Album not found.")

        connection.execute(
            "DELETE FROM photos WHERE album_id = ?",
            (album_id,),
        )
        connection.execute(
            "DELETE FROM albums WHERE id = ?",
            (album_id,),
        )

    album_folder = STORAGE_DIR / album_id

    if album_folder.exists():
        import shutil
        shutil.rmtree(album_folder)

    return {"message": "Album deleted."}


@app.get("/api/albums/{album_id}/photos")
def list_photos(album_id: str):
    with get_connection() as connection:
        album = connection.execute(
            "SELECT id FROM albums WHERE id = ?",
            (album_id,),
        ).fetchone()

        if not album:
            raise HTTPException(404, "Album not found.")

        rows = connection.execute(
            "SELECT * FROM photos WHERE album_id = ? ORDER BY created_at DESC",
            (album_id,),
        ).fetchall()

    return [
        {
            "id": row["id"],
            "name": row["original_name"],
            "url": f"/storage/{album_id}/{row['filename']}",
        }
        for row in rows
    ]


@app.post("/api/albums/{album_id}/photos")
async def upload_photos(
    album_id: str,
    files: list[UploadFile] = File(...),
):
    with get_connection() as connection:
        album = connection.execute(
            "SELECT id FROM albums WHERE id = ?",
            (album_id,),
        ).fetchone()

    if not album:
        raise HTTPException(404, "Album not found.")

    album_folder = STORAGE_DIR / album_id
    album_folder.mkdir(parents=True, exist_ok=True)

    uploaded = []

    for upload in files:
        contents = await upload.read()

        if not contents:
            continue

        if len(contents) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                413,
                f"{upload.filename} exceeds the 25 MB upload limit.",
            )

        try:
            image = Image.open(io.BytesIO(contents))
            image.verify()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(
                400,
                f"{upload.filename} is not a valid image.",
            )

        extension = Path(upload.filename or "").suffix.lower()
        allowed_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

        if extension not in allowed_extensions:
            raise HTTPException(
                400,
                f"Unsupported image extension: {extension}",
            )

        photo_id = str(uuid.uuid4())
        filename = f"{photo_id}{extension}"
        destination = album_folder / filename

        destination.write_bytes(contents)

        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO photos (id, album_id, filename, original_name)
                VALUES (?, ?, ?, ?)
                """,
                (photo_id, album_id, filename, upload.filename or filename),
            )

        uploaded.append({
            "id": photo_id,
            "name": upload.filename or filename,
            "url": f"/storage/{album_id}/{filename}",
        })

    return {
        "uploaded": len(uploaded),
        "photos": uploaded,
    }


@app.delete("/api/albums/{album_id}/photos/{photo_id}")
def delete_photo(album_id: str, photo_id: str):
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

    path = STORAGE_DIR / album_id / photo["filename"]

    if path.exists():
        path.unlink()

    return {"message": "Photo deleted."}
