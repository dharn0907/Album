const fs = require("fs");

const file = "src/App.jsx";
let code = fs.readFileSync(file, "utf8");

function replaceOnce(oldText, newText, label) {
  if (!code.includes(oldText)) {
    console.error("Could not find section:", label);
    process.exit(1);
  }
  code = code.replace(oldText, newText);
  console.log("Updated:", label);
}

replaceOnce(
  'import { useMemo, useRef, useState } from "react";',
  'import { useEffect, useMemo, useRef, useState } from "react";\nimport axios from "axios";',
  "React imports"
);

replaceOnce(
  'const initialAlbums = [\n  { id: 1, name: "Family Memories", description: "Family gatherings and celebrations", photos: 0, color: "violet" },\n  { id: 2, name: "College Events", description: "Campus life and special occasions", photos: 0, color: "blue" },\n  { id: 3, name: "Travel Collection", description: "Trips, adventures and places", photos: 0, color: "orange" },\n];',
  'const API_BASE = "http://127.0.0.1:8000";\nconst api = axios.create({ baseURL: API_BASE });\nconst albumColors = ["violet", "blue", "orange", "green"];\n\nfunction normalizePhoto(photo) {\n  return { ...photo, url: photo.url.startsWith("http") ? photo.url : `${API_BASE}${photo.url}` };\n}',
  "API configuration"
);

replaceOnce(
  'const [albums, setAlbums] = useState(initialAlbums);',
  'const [albums, setAlbums] = useState([]);',
  "Initial albums"
);

replaceOnce(
  '  const [photos, setPhotos] = useState({});',
  '  const [photos, setPhotos] = useState({});\n  const [loadingAlbums, setLoadingAlbums] = useState(true);',
  "Loading state"
);

replaceOnce(
  '  const totalPhotos = useMemo(\n    () => Object.values(photos).reduce((sum, list) => sum + list.length, 0),\n    [photos]\n  );',
  `  const totalPhotos = useMemo(
    () => Object.values(photos).reduce((sum, list) => sum + list.length, 0),
    [photos]
  );

  useEffect(() => {
    let active = true;

    async function loadWorkspace() {
      try {
        const response = await api.get("/api/albums");
        const loadedAlbums = response.data.map((album, index) => ({
          ...album,
          color: albumColors[index % albumColors.length],
        }));

        const photoResults = await Promise.all(
          loadedAlbums.map(async album => {
            const result = await api.get(\`/api/albums/\${album.id}/photos\`);
            return [album.id, result.data.map(normalizePhoto)];
          })
        );

        if (!active) return;

        setAlbums(loadedAlbums);
        setPhotos(Object.fromEntries(photoResults));
      } catch (error) {
        if (active) {
          notify(error.response?.data?.detail || "Could not load albums from the backend.");
        }
      } finally {
        if (active) setLoadingAlbums(false);
      }
    }

    loadWorkspace();

    return () => {
      active = false;
    };
  }, []);`,
  "Load albums and photos from backend"
);

replaceOnce(
  `  function createAlbum(e) {
    e.preventDefault();
    if (!albumName.trim()) return;
    const album = {
      id: Date.now(),
      name: albumName.trim(),
      description: albumDescription.trim() || "Your photo collection",
      photos: 0,
      color: ["violet", "blue", "orange", "green"][albums.length % 4],
    };
    setAlbums(prev => [...prev, album]);
    setAlbumName("");
    setAlbumDescription("");
    setShowCreate(false);
    setSelectedAlbum(album);
    setPage("album");
  }`,
  `  async function createAlbum(e) {
    e.preventDefault();
    if (!albumName.trim()) return;

    try {
      const form = new FormData();
      form.append("name", albumName.trim());
      form.append("description", albumDescription.trim());

      const response = await api.post("/api/albums", form);
      const album = {
        ...response.data,
        color: albumColors[albums.length % albumColors.length],
      };

      setAlbums(prev => [...prev, album]);
      setPhotos(prev => ({ ...prev, [album.id]: [] }));
      setAlbumName("");
      setAlbumDescription("");
      setShowCreate(false);
      setSelectedAlbum(album);
      setPage("album");
      notify("Album created successfully.");
    } catch (error) {
      notify(error.response?.data?.detail || "Could not create album.");
    }
  }`,
  "Persistent album creation"
);

replaceOnce(
  `  function addPhotos(files, albumId) {
    if (!files?.length) return;
    const valid = Array.from(files).filter(file => file.type.startsWith("image/"));
    const additions = valid.map(file => ({
      id: \`\${Date.now()}-\${Math.random()}\`,
      name: file.name,
      url: URL.createObjectURL(file),
      file,
    }));
    setPhotos(prev => ({
      ...prev,
      [albumId]: [...(prev[albumId] || []), ...additions],
    }));
    setAlbums(prev => prev.map(a =>
      a.id === albumId ? { ...a, photos: (photos[albumId]?.length || 0) + additions.length } : a
    ));
    notify(\`\${additions.length} photo\${additions.length === 1 ? "" : "s"} added to this session.\`);
  }`,
  `  async function addPhotos(files, albumId) {
    if (!files?.length) return;

    const valid = Array.from(files).filter(file => file.type.startsWith("image/"));
    if (!valid.length) {
      notify("Please select valid image files.");
      return;
    }

    try {
      const form = new FormData();
      valid.forEach(file => form.append("files", file));

      const response = await api.post(\`/api/albums/\${albumId}/photos\`, form);
      const additions = response.data.photos.map(normalizePhoto);

      setPhotos(prev => ({
        ...prev,
        [albumId]: [...(prev[albumId] || []), ...additions],
      }));

      setAlbums(prev => prev.map(album =>
        album.id === albumId
          ? { ...album, photos: (album.photos || 0) + additions.length }
          : album
      ));

      notify(\`\${additions.length} photo\${additions.length === 1 ? "" : "s"} uploaded successfully.\`);
    } catch (error) {
      notify(error.response?.data?.detail || "Photo upload failed.");
    } finally {
      if (uploadRef.current) uploadRef.current.value = "";
    }
  }`,
  "Backend photo upload"
);

replaceOnce(
  `  function removePhoto(albumId, photoId) {
    setPhotos(prev => ({
      ...prev,
      [albumId]: (prev[albumId] || []).filter(p => p.id !== photoId),
    }));
    setAlbums(prev => prev.map(a =>
      a.id === albumId ? { ...a, photos: Math.max(0, a.photos - 1) } : a
    ));
  }`,
  `  async function removePhoto(albumId, photoId) {
    try {
      await api.delete(\`/api/albums/\${albumId}/photos/\${photoId}\`);

      setPhotos(prev => ({
        ...prev,
        [albumId]: (prev[albumId] || []).filter(photo => photo.id !== photoId),
      }));

      setAlbums(prev => prev.map(album =>
        album.id === albumId
          ? { ...album, photos: Math.max(0, (album.photos || 0) - 1) }
          : album
      ));

      notify("Photo deleted.");
    } catch (error) {
      notify(error.response?.data?.detail || "Could not delete photo.");
    }
  }`,
  "Backend photo deletion"
);

replaceOnce(
  '<small>In this browser session</small>',
  '<small>Stored in your workspace</small>',
  "Photo statistics label"
);

replaceOnce(
  '<span>{(photos[selectedAlbum.id] || []).length} photos in this session</span>',
  '<span>{(photos[selectedAlbum.id] || []).length} photos</span>',
  "Gallery photo count"
);

replaceOnce(
  '<p>Choose an album and reference image to get started. Backend search integration is pending.</p>',
  '<p>Choose an album and reference image to get started.</p>',
  "Search placeholder text"
);

replaceOnce(
  '<div className="settings-footer"><div><strong>Model preferences</strong><p>Selections are currently local to this browser session.</p></div>',
  '<div className="settings-footer"><div><strong>Model preferences</strong><p>Selections are currently stored in this browser session.</p></div>',
  "Settings label"
);

replaceOnce(
  '  return (\n    <div className="app-shell">',
  '  return (\n    <div className="app-shell">',
  "App render"
);

fs.writeFileSync(file, code, "utf8");
console.log("\\nApp.jsx integration changes saved.");
