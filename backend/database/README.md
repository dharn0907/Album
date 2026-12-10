# Album database storage layout

All album-owned files live under `backend/database/albums/`.

Each album gets a stable, unique directory:

```text
backend/
└── database/
    ├── album.db                         # Album catalogue and photo metadata
    └── albums/
        ├── birthday_album_<id-prefix>/
        │   ├── photos/                  # Original uploaded images
        │   ├── embeddings/
        │   │   └── embeddings.sqlite3   # Face vectors and per-face metadata
        │   └── faiss/
        │       └── index.faiss         # Search index for this album only
        └── college_event_<id-prefix>/
            ├── photos/
            ├── embeddings/
            │   └── embeddings.sqlite3
            └── faiss/
                └── index.faiss
```

The album name is sanitized for the folder name, and the first eight characters of
the album UUID are appended to avoid collisions between albums with identical names.

## Migration

On backend startup, existing photos are moved from the old
`backend/storage/albums/<album_id>/` directory into the matching album's `photos/`
directory. Existing FAISS files are copied into that album's `faiss/index.faiss`.
Existing embedding rows are copied into the album's `embeddings/embeddings.sqlite3`.
The old global embedding table is dropped only after the per-album copies have been
verified by row count. Old FAISS files are left in the legacy directory as a safety
copy; new API operations use only the per-album paths.

## Runtime behavior

- Uploads are written directly into the selected album's `photos/` directory.
- Face embeddings are written to that album's own SQLite database.
- FAISS is built and loaded from that album's own `faiss/index.faiss`.
- Uploading or deleting a photo marks only that album's index as stale.
- Deleting an album removes only its own directory and catalogue records.
- `backend/database/album.db` remains the small central catalogue for album names,
  descriptions, photo metadata, and index status; face vectors are not stored there.
