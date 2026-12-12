from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid


class SightRadarError(RuntimeError):
    def __init__(self, status: int, detail: str):
        self.status = status
        self.detail = detail
        super().__init__(detail)


class SightRadarClient:
    BASE_URL = "https://api.sightradar.com"

    def __init__(self):
        self.api_key = os.getenv("SIGHTRADAR_API_KEY", "").strip()
        if not self.api_key:
            raise SightRadarError(503, "SIGHTRADAR_API_KEY is not configured in backend/.env")

    @staticmethod
    def collection_id(album_id: str) -> str:
        return "album-" + uuid.UUID(album_id).hex

    def _send(self, path: str, image: bytes, filename: str, fields: dict | None = None):
        boundary = "----AlbumSightRadar" + uuid.uuid4().hex
        chunks = []
        for name, value in (fields or {}).items():
            chunks.extend([
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                str(value).encode(),
                b"\r\n",
            ])
        chunks.extend([
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="file"; filename="{os.path.basename(filename)}"\r\n'.encode(),
            b"Content-Type: application/octet-stream\r\n\r\n",
            image,
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ])
        url = self.BASE_URL + path
        request = urllib.request.Request(
            url, data=b"".join(chunks), method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                payload = json.loads(raw)
                detail = payload.get("detail") or payload.get("message") or payload.get("error") or raw
            except ValueError:
                detail = raw or str(exc)
            raise SightRadarError(exc.code, str(detail)) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise SightRadarError(502, f"Could not reach SightRadar: {exc}") from exc

    def index_photo(self, collection_id: str, photo_id: str, image: bytes, filename: str):
        path = f"/v1/collections/{urllib.parse.quote(collection_id, safe='')}/index"
        return self._send(path, image, filename, {"photoId": photo_id})

    def search(self, collection_id: str, image: bytes, filename: str, threshold: float = 0.42, limit: int = 100):
        path = f"/v1/collections/{urllib.parse.quote(collection_id, safe='')}/search"
        return self._send(path, image, filename, {"threshold": threshold, "limit": limit})
