# Persistent face indexing

Album uses a combined SQLite + FAISS design.

## Storage layout

- Original photos: `backend/storage/albums/<album_id>/`
- Canonical face embeddings and metadata: `face_embeddings` table in `backend/database/album.db`
- Search index: `backend/storage/faiss/<album_id>.faiss`

Each face embedding is stored as a normalized 512-dimensional float32 vector in SQLite. FAISS stores a searchable copy in an `IndexIDMap2(IndexFlatIP)` index. FAISS IDs are SQLite face-row IDs, so search hits map back to the original photo records.

## Workflow

1. Upload photos to an album.
2. Call `POST /api/albums/{album_id}/index` to scan the album. Each photo is read once during this indexing pass; detected faces are embedded and persisted. The FAISS index is written to a temporary file and atomically renamed into place.
3. Call `GET /api/albums/{album_id}/index-status` to inspect indexing state and counts.
4. Call `POST /api/albums/{album_id}/search` with multipart field `reference` containing the reference image. The API loads the album's FAISS file for that request, embeds the largest detected face in the reference image, searches the index, maps face IDs through SQLite, and returns matching original photos.
5. The request releases the FAISS index and inference sessions after the response work completes. The SQLite embeddings and FAISS file remain on SSD.

## Consistency

Adding or deleting a photo marks the album index as `stale`. Search is rejected until the album is re-indexed. Re-indexing rebuilds the album's embeddings and FAISS file. Changing detector or recognizer settings also requires a re-index because embeddings are model-dependent.

## API examples

PowerShell initial indexing:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/albums/<ALBUM_ID>/index
Invoke-RestMethod http://127.0.0.1:8000/api/albums/<ALBUM_ID>/index-status
```

PowerShell face search:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/albums/<ALBUM_ID>/search" -F "reference=@D:\\photos\\reference.jpg"
```

## Important notes

- The FAISS index is loaded into process RAM for the duration of a search; it is not permanently held as a global in-memory index.
- Index construction reads SQLite embeddings in batches of 1,024 to bound temporary vector memory.
- SQLite is the canonical embedding store; FAISS is the optimized search structure.
- The current similarity threshold in `backend/config.py` is provisional, not calibrated. Validate it against representative positive and negative reference-photo pairs before relying on it.
- Model-specific preprocessing must be validated against each model's export/training implementation before making accuracy claims.
- The current API uses the detector and recognizer selected in `backend/config.py` / environment variables. Changing either requires re-indexing.
