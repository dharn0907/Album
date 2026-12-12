import { useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";
import {
  LayoutDashboard, Images, Search, Settings, Plus, Upload,
  Camera, ChevronRight, Menu, X, FolderOpen, Image as ImageIcon,
  ScanFace, SlidersHorizontal, Sparkles, Trash2, ArrowUpRight,
  CheckCircle2, Clock3, ShieldCheck, SearchCheck, Users,
  MoreHorizontal, CloudUpload, ArrowLeft, RefreshCw
} from "lucide-react";
import "./App.css";

const API_BASE = "http://127.0.0.1:8000";
const api = axios.create({ baseURL: API_BASE });
const albumColors = ["violet", "blue", "orange", "green"];

function normalizePhoto(photo) {
  return { ...photo, url: photo.url.startsWith("http") ? photo.url : `${API_BASE}${photo.url}` };
}

function App() {
  const [page, setPage] = useState("overview");
  const [albums, setAlbums] = useState([]);
  const [selectedAlbum, setSelectedAlbum] = useState(null);
  const [showCreate, setShowCreate] = useState(false);
  const [albumName, setAlbumName] = useState("");
  const [albumDescription, setAlbumDescription] = useState("");
  const [photos, setPhotos] = useState({});
  const [loadingAlbums, setLoadingAlbums] = useState(true);
  const [reference, setReference] = useState(null);
  const [searchAlbum, setSearchAlbum] = useState("");
  const [menuOpen, setMenuOpen] = useState(false);
  const [notice, setNotice] = useState("");
  const [detector, setDetector] = useState("scrfd_10g_kps");
  const [recognizer, setRecognizer] = useState("arcface_r50");
  const [modelCatalog, setModelCatalog] = useState({ detectors: [], recognizers: [] });
  const [searching, setSearching] = useState(false);
  const [indexing, setIndexing] = useState(false);
  const [indexStatus, setIndexStatus] = useState(null);
  const [searchResults, setSearchResults] = useState([]);
  const [searchReason, setSearchReason] = useState("");
  const [sightRadarReady, setSightRadarReady] = useState(false);
  const [searchElapsed, setSearchElapsed] = useState(null);
  const [viewPhoto, setViewPhoto] = useState(null);
  const uploadRef = useRef(null);
  const referenceRef = useRef(null);

  useEffect(() => {
    let active = true;
    api.get("/api/models").then(({ data }) => {
      if (!active) return;
      setModelCatalog(data);
      setDetector(data.detector);
      setRecognizer(data.recognizer);
    }).catch(() => {
      if (active) notify("Could not load model availability from the backend.");
    });
    return () => { active = false; };
  }, []);

  const selectedDetectorInstalled = modelCatalog.detectors.find(model => model.id === detector)?.installed;
  const selectedRecognizerInstalled = modelCatalog.recognizers.find(model => model.id === recognizer)?.installed;

  const totalPhotos = useMemo(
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
            const result = await api.get(`/api/albums/${album.id}/photos`);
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
  }, []);

  async function saveModelPreferences() {
    try {
      const { data } = await api.post("/api/models/preferences", { detector, recognizer });
      notify(data.message || "Model preferences saved.");
      const refreshed = await api.get("/api/models");
      setModelCatalog(refreshed.data);
    } catch (error) {
      const detail = error.response?.data?.detail;
      const message = typeof detail === "string" ? detail : detail?.missing
        ? `Download required model files first: ${detail.missing.join(", ")}`
        : "Could not save model preferences.";
      notify(message);
    }
  }

  function notify(message) {
    setNotice(message);
    window.clearTimeout(window.__albumToast);
    window.__albumToast = window.setTimeout(() => setNotice(""), 3500);
  }

  async function createAlbum(e) {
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
  }

  async function addPhotos(files, albumId) {
    if (!files?.length) return;

    const valid = Array.from(files).filter(file => file.type.startsWith("image/"));
    if (!valid.length) {
      notify("Please select valid image files.");
      return;
    }

    try {
      const form = new FormData();
      valid.forEach(file => form.append("files", file));

      const response = await api.post(`/api/albums/${albumId}/photos`, form);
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

      notify(`${additions.length} photo${additions.length === 1 ? "" : "s"} uploaded successfully.`);
    } catch (error) {
      notify(error.response?.data?.detail || "Photo upload failed.");
    } finally {
      if (uploadRef.current) uploadRef.current.value = "";
    }
  }

  function openAlbum(album) {
    setSelectedAlbum(album);
    setPage("album");
  }

  async function deleteAlbum(album) {
    const confirmed = window.confirm(
      `Permanently delete "${album.name}" and ALL its data? This removes uploaded photos, face embeddings, the FAISS index, and database records. This cannot be undone and no backup will be kept.`
    );
    if (!confirmed) return;

    try {
      await api.delete(`/api/albums/${album.id}`);
      setAlbums(prev => prev.filter(item => item.id !== album.id));
      setPhotos(prev => {
        const next = { ...prev };
        delete next[album.id];
        return next;
      });
      if (searchAlbum === album.id) {
        setSearchAlbum("");
        setIndexStatus(null);
        setSearchResults([]);
      }
      if (selectedAlbum?.id === album.id) {
        setSelectedAlbum(null);
        setPage("albums");
      }
      notify(`Album "${album.name}" and all its data were permanently deleted.`);
    } catch (error) {
      notify(error.response?.data?.detail || "Could not delete album.");
    }
  }

  async function removePhoto(albumId, photoId) {
    try {
      await api.delete(`/api/albums/${albumId}/photos/${photoId}`);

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
  }

  async function refreshIndexStatus(albumId = searchAlbum) {
    if (!albumId) { setIndexStatus(null); setSightRadarReady(false); return; }
    try {
      const response = await api.get(`/api/albums/${albumId}/sightradar/index-status`);
      setIndexStatus(response.data);
      setSightRadarReady(response.data.status === "ready" && Number(response.data.processed_photos) >= Number(response.data.photos) && Number(response.data.photos) > 0);
    } catch {
      setIndexStatus(null);
      setSightRadarReady(false);
    }
  }

  useEffect(() => {
    if (!searchAlbum || !(indexing || indexStatus?.status === "indexing")) return;
    const timer = window.setInterval(() => refreshIndexStatus(searchAlbum), 800);
    return () => window.clearInterval(timer);
  }, [searchAlbum, indexing, indexStatus?.status]);

  const indexTotal = Number(indexStatus?.photos ?? albums.find(a => a.id === searchAlbum)?.photos ?? 0);
  const indexProcessed = Math.min(indexTotal, Number(indexStatus?.processed_photos ?? (indexStatus?.status === "ready" ? indexStatus?.photos : 0) ?? 0));
  const indexRemaining = Math.max(0, indexTotal - indexProcessed);
  const indexPercent = indexTotal > 0 ? Math.round(indexProcessed / indexTotal * 100) : 0;
  const indexRunning = indexing || indexStatus?.status === "indexing";
  const indexReady = sightRadarReady && !indexRunning;

  async function runIndexing() {
    if (!searchAlbum) { notify("Choose an album first."); return; }
    setIndexing(true);
    setSightRadarReady(false);
    setIndexStatus(prev => ({ ...(prev || {}), status: "indexing", photos: indexTotal, processed_photos: 0 }));
    setSearchResults([]);
    setSearchReason("");
    try {
      const response = await api.post(`/api/albums/${searchAlbum}/sightradar/index`);
      const result = response.data;
      setIndexStatus(result);
      setSightRadarReady(result.status === "ready" && result.photos_indexed > 0);
      notify(`SightRadar indexed ${result.photos_indexed}/${result.photos_total} photos in ${formatElapsed(result.elapsed_seconds)}.`);
      if (result.photos_failed > 0) notify(`SightRadar indexed ${result.photos_indexed}/${result.photos_total}; ${result.photos_failed} failed.`);
    } catch (error) {
      setSightRadarReady(false);
      setIndexStatus(prev => ({ ...(prev || {}), status: "failed" }));
      notify(error.response?.data?.detail || "SightRadar indexing failed.");
    } finally {
      setIndexing(false);
    }
  }

  async function startSearch() {
    if (!reference || !searchAlbum) {
      notify("Choose an album and upload a reference face first.");
      return;
    }
    if (!indexReady) { notify("Please wait until album indexing is complete."); return; }
    setSearching(true);
    setSearchResults([]);
    setSearchElapsed(null);
    try {
      const form = new FormData();
      form.append("reference", reference.file);
      const response = await api.post(`/api/albums/${searchAlbum}/sightradar/search?limit=100`, form);
      const matches = (response.data.matches || []).map(match => ({
        ...match,
        url: match.url.startsWith("http") ? match.url : `${API_BASE}${match.url}`,
      }));
      setSearchResults(matches);
      setSearchReason(response.data.reason || "");
      setSearchElapsed(response.data.elapsed_seconds ?? null);
      notify(`SightRadar found ${matches.length} matching photos in ${formatElapsed(response.data.elapsed_seconds)}.`);
    } catch (error) {
      notify(error.response?.data?.detail || "Face search failed.");
      refreshIndexStatus();
    } finally {
      setSearching(false);
    }
  }

  const navItems = [
    { id: "overview", label: "Overview", icon: LayoutDashboard },
    { id: "albums", label: "My Albums", icon: Images },
    { id: "search", label: "Face Search", icon: ScanFace },
  ];

  return (
    <div className="app-shell">
      <aside className={`sidebar ${menuOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-icon"><Images size={22} /></div>
          <span>album<span className="brand-dot">.</span></span>
          <button className="mobile-close" onClick={() => setMenuOpen(false)}><X size={19}/></button>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <nav className="nav-list">
          {navItems.map(item => (
            <button key={item.id}
              className={`nav-item ${page === item.id || (page === "album" && item.id === "albums") ? "active" : ""}`}
              onClick={() => { setPage(item.id); setMenuOpen(false); }}>
              <item.icon size={19} strokeWidth={1.8}/>
              <span>{item.label}</span>
              {item.id === "albums" && <span className="nav-count">{albums.length}</span>}
            </button>
          ))}
        </nav>

        <div className="sidebar-divider"/>
        <div className="workspace-label">PREFERENCES</div>
        <button className={`nav-item ${page === "settings" ? "active" : ""}`}
          onClick={() => { setPage("settings"); setMenuOpen(false); }}>
          <Settings size={19} strokeWidth={1.8}/><span>Settings</span>
        </button>

        <div className="sidebar-bottom">
          <div className="storage-card">
            <div className="storage-icon"><ShieldCheck size={18}/></div>
            <div className="storage-title">Privacy first</div>
            <p>Face processing is designed to happen on demand.</p>
            <div className="storage-status"><span/> Local workspace</div>
          </div>
          <div className="profile">
            <div className="avatar">A</div>
            <div className="profile-info"><strong>My Workspace</strong><span>Personal account</span></div>
            <MoreHorizontal size={19} className="muted-icon"/>
          </div>
        </div>
      </aside>

      {menuOpen && <div className="mobile-overlay" onClick={() => setMenuOpen(false)}/>}

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button className="mobile-menu" onClick={() => setMenuOpen(true)}><Menu size={21}/></button>
            <div className="breadcrumb">Workspace <ChevronRight size={14}/> <strong>{page === "album" ? selectedAlbum?.name : page === "overview" ? "Overview" : page === "albums" ? "My Albums" : page === "search" ? "Face Search" : "Settings"}</strong></div>
          </div>
          <div className="topbar-right">
            <div className="system-status"><span/> System ready</div>
            <div className="top-avatar">A</div>
          </div>
        </header>

        <div className="page-content">
          {page === "overview" && (
            <>
              <section className="welcome-row">
                <div>
                  <div className="eyebrow"><Sparkles size={14}/> YOUR PERSONAL PHOTO SPACE</div>
                  <h1>Your memories,<br/><span>beautifully organized.</span></h1>
                  <p className="welcome-copy">Keep your photos together. Find the people you're looking for.</p>
                </div>
                <div className="welcome-art">
                  <div className="art-orbit orbit-one"/><div className="art-orbit orbit-two"/>
                  <div className="art-center"><ScanFace size={46}/></div>
                  <div className="art-chip chip-one"><Images size={17}/></div>
                  <div className="art-chip chip-two"><Search size={17}/></div>
                  <div className="art-chip chip-three"><Sparkles size={17}/></div>
                </div>
              </section>

              <section className="stats-grid">
                <div className="stat-card"><div className="stat-top"><span>Total albums</span><FolderOpen size={18}/></div><strong>{albums.length}</strong><small>Your photo collections</small></div>
                <div className="stat-card"><div className="stat-top"><span>Photos added</span><Images size={18}/></div><strong>{totalPhotos}</strong><small>Stored in your workspace</small></div>
                <div className="stat-card"><div className="stat-top"><span>Face searches</span><ScanFace size={18}/></div><strong>—</strong><small>Ready when you are</small></div>
              </section>

              <section className="section-block">
                <div className="section-heading"><div><h2>Your albums</h2><p>Collections for every moment.</p></div><button className="text-button" onClick={() => setPage("albums")}>View all <ArrowUpRight size={16}/></button></div>
                <AlbumGrid albums={albums.slice(0, 3)} photos={photos} onOpen={openAlbum} onCreate={() => setShowCreate(true)}/>
              </section>

              <section className="quick-search">
                <div className="quick-search-icon"><ScanFace size={25}/></div>
                <div className="quick-search-text"><h3>Looking for someone?</h3><p>Upload a reference photo and find matching faces across an album.</p></div>
                <button className="primary-button" onClick={() => setPage("search")}>Start face search <ChevronRight size={17}/></button>
              </section>
            </>
          )}

          {page === "albums" && (
            <>
              <PageHeading eyebrow="YOUR COLLECTIONS" title="My albums" subtitle="All your photo collections, in one place."
                action={<button className="primary-button" onClick={() => setShowCreate(true)}><Plus size={17}/> Create album</button>}/>
              <AlbumGrid albums={albums} photos={photos} onOpen={openAlbum} onCreate={() => setShowCreate(true)}/>
            </>
          )}

          {page === "album" && selectedAlbum && (
            <>
              <button className="back-button" onClick={() => setPage("albums")}><ArrowLeft size={16}/> Back to albums</button>
              <PageHeading eyebrow="PHOTO COLLECTION" title={selectedAlbum.name} subtitle={selectedAlbum.description}
                action={<div className="album-heading-actions"><button className="delete-album-button" onClick={() => deleteAlbum(selectedAlbum)}><Trash2 size={16}/> Delete album</button><button className="primary-button" onClick={() => uploadRef.current?.click()}><Upload size={17}/> Add photos</button></div>}/>
              <input ref={uploadRef} type="file" accept="image/*" multiple hidden onChange={e => addPhotos(e.target.files, selectedAlbum.id)}/>
              <div className="gallery-toolbar"><span>{(photos[selectedAlbum.id] || []).length} photos</span><button className="subtle-button" onClick={() => setPage("search")}><ScanFace size={16}/> Search this album</button></div>
              {(photos[selectedAlbum.id] || []).length > 0 ? (
                <div className="photo-grid">
                  {(photos[selectedAlbum.id] || []).map(photo => (
                    <div className="photo-card" key={photo.id}><img src={photo.url} alt={photo.name}/><div className="photo-overlay"><span>{photo.name}</span><button onClick={() => removePhoto(selectedAlbum.id, photo.id)} title="Remove photo"><Trash2 size={16}/></button></div></div>
                  ))}
                </div>
              ) : (
                <EmptyState icon={ImageIcon} title="This album is waiting for memories"
                  description="Add photos to start building your collection."
                  action={<button className="primary-button" onClick={() => uploadRef.current?.click()}><Upload size={17}/> Upload photos</button>}/>
              )}
            </>
          )}

          {page === "search" && (
            <>
              <PageHeading eyebrow="INTELLIGENT PHOTO DISCOVERY" title="Find a face." subtitle="Choose an album and upload a reference photo to search for matching faces."/>
              <div className="search-layout">
                <section className="search-panel">
                  <div className="panel-heading"><div className="step-number">01</div><div><h3>Select an album</h3><p>Choose where you want to search.</p></div></div>
                  <select className="album-select" value={searchAlbum} onChange={e => { setSearchAlbum(e.target.value); setSearchResults([]); setSearchReason(""); setSightRadarReady(false); refreshIndexStatus(e.target.value); }}>
                    <option value="">Choose an album...</option>
                    {albums.map(a => <option key={a.id} value={a.id}>{a.name}</option>)}
                  </select>
                  <div className="model-note" style={{ marginTop: 10 }}>
                    {indexReady ? "Ready · SightRadar cloud index" : `Index status: ${indexStatus?.status || "not indexed"}`}
                  </div>
                  <div className={`index-progress-card ${indexRunning ? "is-indexing" : indexReady ? "is-complete" : ""}`}>
                    <div className="index-progress-heading"><div className="index-progress-icon"><ScanFace size={19}/></div><div><strong>{indexRunning ? "Building your face index" : indexReady ? "Your album is ready" : "Album indexing"}</strong><span>{indexRunning ? "Uploading and indexing photos with SightRadar" : indexReady ? "Photos have been indexed by SightRadar" : "Start indexing to prepare your photos for search"}</span></div>{indexRunning ? <RefreshCw className="spin index-live-icon" size={18}/> : indexReady ? <CheckCircle2 className="index-done-icon" size={19}/> : <Clock3 className="index-wait-icon" size={18}/>}</div>
                    <div className="index-progress-track"><div className="index-progress-fill" style={{ width: `${indexReady ? 100 : indexPercent}%` }}/></div>
                    <div className="index-progress-stats"><div><strong>{indexTotal}</strong><span>Photos added</span></div><div><strong>{indexReady ? indexTotal : indexProcessed}</strong><span>Processed</span></div><div><strong>{indexReady ? 0 : indexRemaining}</strong><span>Remaining</span></div></div>
                    <div className="index-progress-foot"><span>{indexRunning ? "Elapsed " + formatElapsed(indexStatus?.elapsed_seconds) : indexReady ? "Completed in " + formatElapsed(indexStatus?.elapsed_seconds) : "Waiting to start"}</span><strong>{indexReady ? 100 : indexPercent}%</strong></div>
                  </div>
                  <button className="subtle-button" style={{ marginTop: 10, width: "100%", justifyContent: "center" }} disabled={!searchAlbum || indexing} onClick={runIndexing}>
                    {indexing ? <><RefreshCw size={16} className="spin"/> Indexing album...</> : <><ScanFace size={16}/> {sightRadarReady ? "Rebuild SightRadar index" : "Index with SightRadar"}</>}
                  </button>
                  <div className="panel-heading second-step"><div className="step-number">02</div><div><h3>Upload reference face</h3><p>Use a clear photo of the person.</p></div></div>
                  <input ref={referenceRef} type="file" accept="image/*" hidden onChange={e => {
                    const file = e.target.files?.[0];
                    if (file) setReference({ file, url: URL.createObjectURL(file) });
                  }}/>
                  <button className={`reference-upload ${reference ? "has-reference" : ""}`} onClick={() => referenceRef.current?.click()}>
                    {reference ? <><img src={reference.url} alt="Reference face"/><span className="reference-replace">Change photo</span></> :
                      <><div className="upload-circle"><CloudUpload size={25}/></div><strong>Choose a reference photo</strong><span>Browse files from your device</span><small>JPG, PNG or WEBP</small></>}
                  </button>
                  <div className="privacy-note"><ShieldCheck size={17}/><span>Reference image is sent to your backend and processed by SightRadar for matching.</span></div>
                  {indexReady && <button className="primary-button search-submit" disabled={searching || !reference} onClick={startSearch}>
                    {searching ? <><RefreshCw size={17} className="spin"/> Preparing...</> : <><Search size={17}/> Search faces</>}
                  </button>}
                  {indexRunning && <div className="search-wait-message"><RefreshCw size={15} className="spin"/> Search will appear when indexing is complete.</div>}
                </section>

                <section className="search-info-panel">
                  <div className="search-illustration"><div className="scan-frame"><div className="scan-face-icon"><ScanFace size={64}/></div><div className="scan-line"/></div><div className="scan-sparkle"><Sparkles size={19}/></div></div>
                  <h3>Every face tells a story.</h3>
                  <p>Search through your selected album to discover photos containing the person in your reference image.</p>
                  <div className="feature-list">
                    <div><CheckCircle2 size={17}/><span>Search on demand</span></div>
                    <div><CheckCircle2 size={17}/><span>Original photos as results</span></div>
                    <div><CheckCircle2 size={17}/><span>Temporary face processing</span></div>
                  </div>
                </section>
              </div>
              {searchElapsed !== null && <div className="operation-timing"><Clock3 size={16}/><span>Search completed in <strong>{formatElapsed(searchElapsed)}</strong></span><span>{searchResults.length} matching photos</span></div>}
              {searchResults.length ? (
                <div className="photo-grid" style={{ marginTop: 24 }}>
                  {searchResults.map(match => (
                    <button className="photo-card result-photo-card" key={match.photo_id} type="button" onClick={() => setViewPhoto(match)} aria-label={`Open ${match.name} full size`}>
                      <img src={match.url} alt={match.name}/>
                      <div className="photo-overlay"><span>{match.name} · {match.similarity == null ? "Match" : (match.similarity * 100).toFixed(1) + "%"}</span><span className="result-open-hint">View full photo</span></div>
                    </button>
                  ))}
                </div>
              ) : (
                <div className="results-placeholder"><div className="results-icon"><SearchCheck size={22}/></div><div><strong>Search results will appear here</strong><p>{searchReason === "low_quality_selfie" ? "SightRadar could not detect a clear face. Try a sharper, front-facing photo with good lighting." : "Index the album with SightRadar, then upload a reference image to find matching photos."}</p></div></div>
              )}
            </>
          )}

          {page === "settings" && (
            <>
              <PageHeading eyebrow="CONFIGURATION" title="Settings" subtitle="Configure the face detection and recognition models independently."/>
              <div className="settings-layout">
                <section className="settings-card">
                  <div className="settings-card-icon"><ScanFace size={21}/></div><h3>Face detector</h3><p>Choose the model responsible for locating faces in your photos.</p>
                  <label>Detection model</label>
                  <select className="album-select" value={detector} onChange={e => setDetector(e.target.value)}>
                    <option value="scrfd_500m_kps">SCRFD 500M KPS</option>
                    <option value="scrfd_1g">SCRFD 1G</option>
                    <option value="scrfd_2.5g_kps">SCRFD 2.5G KPS</option>
                    <option value="scrfd_10g_kps">SCRFD 10G KPS</option>
                    <option value="scrfd_34g">SCRFD 34G</option>
                  </select>
                  <div className={`model-note ${selectedDetectorInstalled ? "" : "pending"}`}>{selectedDetectorInstalled ? <CheckCircle2 size={15}/> : <Clock3 size={15}/>} {selectedDetectorInstalled ? "Selected detector model is installed" : "Selected detector is not downloaded yet"}</div>
                </section>
                <section className="settings-card">
                  <div className="settings-card-icon purple"><Sparkles size={21}/></div><h3>Face recognizer</h3><p>Choose the model responsible for comparing facial features.</p>
                  <label>Recognition model</label>
                  <select className="album-select" value={recognizer} onChange={e => setRecognizer(e.target.value)}>
                    <option value="arcface_r50">ArcFace R50</option>
                    <option value="arcface_r100">ArcFace R100</option>
                    <option value="adaface_ir50">AdaFace IR50</option>
                    <option value="adaface_ir101">AdaFace IR101</option>
                    <option value="mobilefacenet">MobileFaceNet</option>
                  </select>
                  <div className={`model-note ${selectedRecognizerInstalled ? "" : "pending"}`}>{selectedRecognizerInstalled ? <CheckCircle2 size={15}/> : <Clock3 size={15}/>} {selectedRecognizerInstalled ? "Selected recognition model is installed" : "Selected recognition model is not downloaded yet"}</div>
                </section>
              </div>
              <div className="settings-footer"><div><strong>Model preferences</strong><p>Preferences are saved by the backend. Re-index albums after changing models.</p></div><button className="primary-button" onClick={saveModelPreferences}>Save preferences</button></div>
            </>
          )}
        </div>
      </main>

      {showCreate && (
        <div className="modal-backdrop" onMouseDown={e => { if (e.target === e.currentTarget) setShowCreate(false); }}>
          <form className="create-modal" onSubmit={createAlbum}>
            <button type="button" className="modal-close" onClick={() => setShowCreate(false)}><X size={19}/></button>
            <div className="modal-icon"><FolderOpen size={23}/></div>
            <h2>Create a new album</h2><p>Give your collection a name and a little description.</p>
            <label>Album name</label><input autoFocus value={albumName} onChange={e => setAlbumName(e.target.value)} placeholder="e.g. Birthday celebrations" required maxLength={60}/>
            <label>Description <span>(optional)</span></label><textarea value={albumDescription} onChange={e => setAlbumDescription(e.target.value)} placeholder="What's this album about?" rows={3}/>
            <div className="modal-actions"><button type="button" className="subtle-button" onClick={() => setShowCreate(false)}>Cancel</button><button className="primary-button" type="submit"><Plus size={16}/> Create album</button></div>
          </form>
        </div>
      )}
      {viewPhoto && <div className="photo-viewer-backdrop" onClick={() => setViewPhoto(null)}>
        <div className="photo-viewer" role="dialog" aria-modal="true" aria-label="Full-size search result photo" onClick={event => event.stopPropagation()}>
          <button className="photo-viewer-close" type="button" onClick={() => setViewPhoto(null)} aria-label="Close photo viewer"><X size={22}/></button>
          <img src={viewPhoto.url} alt={viewPhoto.name}/>
          <div className="photo-viewer-caption"><strong>{viewPhoto.name}</strong><span>{viewPhoto.similarity == null ? "Matched by SightRadar" : (viewPhoto.similarity * 100).toFixed(1) + "% similarity"}</span></div>
        </div>
      </div>}
      {notice && <div className="toast"><CheckCircle2 size={18}/>{notice}</div>}
    </div>
  );
}

function formatElapsed(value) {
  const seconds = Math.max(0, Number(value) || 0);
  if (seconds < 60) return seconds.toFixed(2) + " sec";
  return Math.floor(seconds / 60) + " min " + (seconds % 60).toFixed(1) + " sec";
}

function PageHeading({ eyebrow, title, subtitle, action }) {
  return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></div>{action}</div>;
}

function AlbumGrid({ albums, photos, onOpen, onCreate }) {
  return <div className="album-grid">
    {albums.map((album, index) => {
      const cover = photos[album.id]?.[0]?.url;
      return <button className="album-card" key={album.id} onClick={() => onOpen(album)}>
        <div className={`album-cover ${album.color}`}>
          {cover ? <img src={cover} alt=""/> : <div className="cover-placeholder"><Images size={37}/><span>{String(index + 1).padStart(2, "0")}</span></div>}
          <span className="album-photo-count"><ImageIcon size={13}/>{photos[album.id]?.length || 0}</span>
        </div>
        <div className="album-card-info"><div><h3>{album.name}</h3><p>{album.description}</p></div><ChevronRight size={18}/></div>
      </button>;
    })}
    <button className="new-album-card" onClick={onCreate}><div className="new-album-icon"><Plus size={24}/></div><strong>Create new album</strong><span>Start a new collection</span></button>
  </div>;
}

function EmptyState({ icon: Icon, title, description, action }) {
  return <div className="empty-state"><div className="empty-icon"><Icon size={30}/></div><h3>{title}</h3><p>{description}</p>{action}</div>;
}

export default App;
