// SENTINEL Demo Console — vanilla JS, no framework.
// Talks to the FastAPI backend: status polling at 2 Hz, MJPEG stream
// for video, REST for everything else.

// Commands advance the intent so replies already in flight cannot update
// a newer run. Within an intent, accept status replies in request order.
function isCurrentStatus(request, intent, lastApplied) {
  return request.intent === intent && request.sequence > lastApplied;
}

const statusOrder = { intent: 0, sequence: 0, lastApplied: 0, command: null };

function beginStatusRequest(command = false) {
  if (command) statusOrder.intent += 1;
  const request = { intent: statusOrder.intent, sequence: ++statusOrder.sequence };
  if (command) statusOrder.command = request;
  return request;
}

function acceptStatus(request) {
  if (state.serverDown || !isCurrentStatus(request, statusOrder.intent, statusOrder.lastApplied)) {
    return false;
  }
  statusOrder.lastApplied = request.sequence;
  return true;
}

const $ = (id) => document.getElementById(id);

const els = {
  pill: $("state-pill"),
  elapsed: $("elapsed"),
  btnPause: $("btn-pause"),
  btnStop: $("btn-stop"),
  btnStart: $("btn-start"),
  btnShutdown: $("btn-shutdown"),
  backendBanner: $("backend-banner"),
  errorBox: $("error-box"),
  placeholder: $("video-placeholder"),
  stream: $("stream"),
  alertBanner: $("alert-banner"),
  alertText: $("alert-text"),
  recBadge: $("rec-badge"),
  btnFullscreen: $("btn-fullscreen"),
  videoPanel: $("video-panel"),
  videoSelect: $("video-select"),
  btnDeleteVideo: $("btn-delete-video"),
  noVideos: $("no-videos"),
  webcamIndex: $("webcam-index"),
  weightsSelect: $("weights-select"),
  noWeights: $("no-weights"),
  uploadInput: $("upload-input"),
  uploadStatus: $("upload-status"),
  runForm: $("run-form"),
  runStatusLine: $("run-status-line"),
  snapshotsEmpty: $("snapshots-empty"),
  snapshotsGrid: $("snapshots-grid"),
  btnClearSnapshots: $("btn-clear-snapshots"),
  dialog: $("snapshot-dialog"),
  snapshotFull: $("snapshot-full"),
  snapshotCaption: $("snapshot-caption"),
  snapshotClose: $("snapshot-close"),
  statDisplayFps: $("stat-display-fps"),
  statDetectFps: $("stat-detect-fps"),
  statFrames: $("stat-frames"),
  statDetections: $("stat-detections"),
  statConfirmed: $("stat-confirmed"),
  statSnapshots: $("stat-snapshots"),
};

const state = {
  running: false,
  paused: false,
  starting: false,
  cancelRequested: false,
  // Whether the <img> is attached to the current run's MJPEG stream.
  // Reset on every stop: the backend stream ends when a run stops,
  // and the <img> otherwise keeps showing the dead stream's last
  // frame through the next run (found live: a webcam frame stayed
  // stuck after switching to a video while the backend kept running).
  streamAttached: false,
  lastSnapshotCount: 0,
  pollFailures: 0,
  audioCtx: null,
  // A confirmation can be brief (one analyzed frame), so the banner
  // latches for a few seconds instead of flashing and vanishing.
  lastAlertAt: 0,
  // Set once the server is intentionally stopped: nothing more to poll.
  serverDown: false,
};

const ALERT_LATCH_MS = 5000;

function fmtElapsed(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function fmtStamp(stamp) {
  // "20261121_123045" -> "21 Nov 12:30:45"
  const m = /^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$/.exec(stamp || "");
  if (!m) return stamp || "";
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  return `${m[3]} ${months[Number(m[2]) - 1]} ${m[4]}:${m[5]}:${m[6]}`;
}

function showError(message) {
  els.errorBox.textContent = message;
  els.errorBox.hidden = !message;
}

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status}).`;
    try {
      const body = await res.json();
      if (body && body.detail !== undefined && body.detail !== null) {
        // FastAPI 422 returns detail as an ARRAY of error objects, not
        // a string — joining it raw renders "[object Object]".
        detail = Array.isArray(body.detail)
          ? body.detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
          : body.detail;
      }
    } catch (_) { /* keep the generic message */ }
    throw new Error(detail);
  }
  return res.json();
}

// --- listings ----------------------------------------------------------

async function loadSources() {
  const videos = await api("/api/sources");
  els.videoSelect.innerHTML = "";
  for (const v of videos) {
    const opt = document.createElement("option");
    opt.value = v.name;
    const dur = v.duration_s ? ` — ${Math.round(v.duration_s)}s` : "";
    opt.textContent = `${v.name} (${v.size_mb} MB${dur})`;
    els.videoSelect.appendChild(opt);
  }
  els.noVideos.hidden = videos.length > 0;
  els.videoSelect.disabled = videos.length === 0 || state.running || state.paused || state.starting;
  syncDeleteVideoButton();
}

function syncDeleteVideoButton() {
  const isVideoMode = els.runForm.querySelector('input[name="source-type"]:checked')?.value === "video";
  const selected = els.videoSelect.value || "";
  const canDelete = isVideoMode && selected.startsWith("uploads/");
  els.btnDeleteVideo.hidden = !canDelete;
  els.btnDeleteVideo.disabled = !canDelete || state.running || state.paused || state.starting || state.serverDown;
}

async function loadWeights() {
  const weights = await api("/api/weights");
  els.weightsSelect.innerHTML = "";
  for (const w of weights) {
    const opt = document.createElement("option");
    opt.value = w.id;
    opt.textContent = w.kind === "openvino" ? `${w.label} (OpenVINO)` : `${w.label} (.pt)`;
    els.weightsSelect.appendChild(opt);
  }
  els.noWeights.hidden = weights.length > 0;
  els.weightsSelect.disabled = weights.length === 0;
  els.btnStart.disabled = weights.length === 0 || state.running || state.paused
    || state.starting || state.serverDown;
}

async function loadDefaults() {
  // The operating point comes from the backend (the single source of
  // truth in src/pipeline/thresholds.py) — the inputs start empty
  // until it arrives, so the UI can never disagree with the server.
  const d = await api("/api/defaults");
  $("conf-gun").value = d.conf_gun;
  $("conf-knife").value = d.conf_knife;
}

async function loadSnapshots() {
  const snaps = await api("/api/snapshots");
  els.snapshotsGrid.innerHTML = "";
  els.snapshotsEmpty.hidden = snaps.length > 0;
  for (const s of snaps) {
    const card = document.createElement("button");
    card.className = "snapshot-card";
    card.type = "button";
    card.innerHTML =
      `<img src="${s.url}" alt="${s.class} threat snapshot" loading="lazy">` +
      `<span class="snapshot-meta"><span class="thumb-class">${s.class}</span> · track ${s.track}<br>` +
      `<span class="thumb-time">${fmtStamp(s.timestamp)}</span></span>`;
    card.addEventListener("click", () => {
      els.snapshotFull.src = s.url;
      els.snapshotCaption.textContent = `${s.class} — track ${s.track} — ${fmtStamp(s.timestamp)}`;
      els.dialog.showModal();
    });
    els.snapshotsGrid.appendChild(card);
  }
  return snaps.length;
}

// --- siren (Web Audio; created only after a user gesture) --------------

function ensureAudio() {
  if (!state.audioCtx) {
    try {
      state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    } catch (_) { state.audioCtx = null; }
  }
  if (state.audioCtx && state.audioCtx.state === "suspended") {
    state.audioCtx.resume().catch(() => {});
  }
}

function playSiren() {
  if (!state.audioCtx) return;
  const ctx = state.audioCtx;
  const now = ctx.currentTime;
  // Two-tone siren, ~1.2 s, quiet enough for a demo room.
  for (let i = 0; i < 3; i++) {
    for (const [offset, freq] of [[0, 880], [0.2, 660]]) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.0001, now + i * 0.4 + offset);
      gain.gain.linearRampToValueAtTime(0.12, now + i * 0.4 + offset + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + i * 0.4 + offset + 0.19);
      osc.connect(gain).connect(ctx.destination);
      osc.start(now + i * 0.4 + offset);
      osc.stop(now + i * 0.4 + offset + 0.2);
    }
  }
}

// --- run control --------------------------------------------------------

function setRunningUI(running, starting = false, paused = false) {
  state.running = running;
  state.paused = paused;
  state.starting = starting;
  const active = running || paused;
  const busy = active || starting;
  els.btnStart.disabled = busy || els.weightsSelect.disabled || state.serverDown;
  // Stop stays enabled while starting: it cancels the start (the
  // backend checks the flag after each slow load step). Before, a hung
  // model load left the UI stuck on "Starting" with no cancel.
  els.btnStop.disabled = !(active || starting) || state.serverDown;
  els.btnPause.disabled = !active || state.serverDown;
  els.btnPause.textContent = paused ? "Resume" : "Pause";
  for (const el of els.runForm.querySelectorAll("input, select")) {
    if (el.id === "opt-sound") continue; // siren toggle stays usable
    el.disabled = busy;
  }
  if (!busy) {
    const isVideo = els.runForm.querySelector('input[name="source-type"]:checked')?.value === "video";
    els.videoSelect.disabled = !isVideo || els.videoSelect.options.length === 0;
    els.webcamIndex.disabled = isVideo;
  }
  syncDeleteVideoButton();
  els.recBadge.hidden = !(running && $("opt-save").checked);
}

function setPlaceholderText(title, text) {
  const titleEl = els.placeholder.querySelector(".placeholder-title");
  const textEl = els.placeholder.querySelector(".placeholder-text");
  if (titleEl) titleEl.textContent = title;
  if (textEl) textEl.textContent = text;
}

function detachStream() {
  // The backend MJPEG stream ends with the run; drop the <img>
  // attachment so the next run gets a fresh stream instead of the
  // previous run's last frame, and show the idle placeholder.
  state.streamAttached = false;
  state.lastAlertAt = 0;
  els.stream.hidden = true;
  els.stream.removeAttribute("src");
  els.placeholder.hidden = false;
}

// A failed MJPEG attach (or a dropped connection mid-run) used to
// leave a dead video area under a "Running" pill with no retry: the
// stream was marked attached unconditionally and never re-attached.
// On error, drop the attachment and show a retrying note; the next
// status poll re-attaches while the run is still active.
els.stream.addEventListener("error", () => {
  if (!state.running && !state.paused) return;
  state.streamAttached = false;
  els.stream.hidden = true;
  setPlaceholderText("Stream interrupted", "Retrying…");
  els.placeholder.hidden = false;
});

function showStopping() {
  els.pill.className = "pill pill-starting";
  els.pill.textContent = "Stopping";
  setRunningUI(false, true);
  els.btnStop.disabled = true;
  els.runStatusLine.textContent = "Stopping run…";
}

function applyStatus(s) {
  const busy = ["starting", "running", "paused", "stopping"].includes(s.state);
  if (!busy) state.cancelRequested = false;
  const pill = els.pill;
  pill.className = "pill";
  if (s.state === "stopping" || (busy && state.cancelRequested)) {
    showStopping();
  } else if (s.state === "starting") {
    pill.classList.add("pill-starting");
    pill.textContent = "Warming up";
    setRunningUI(false, true);
    detachStream();
    setPlaceholderText(
      "Warming up…",
      "Loading the model and opening the source. Monitoring starts when the run is ready."
    );
    els.runStatusLine.textContent = "Warming up — monitoring has not started.";
  } else if (s.state === "running") {
    pill.classList.add("pill-running");
    pill.textContent = "Running";
    setRunningUI(true);
    els.runStatusLine.textContent = `Running: ${s.source_label} · ${s.weights_label}`;
    els.stream.hidden = false;
    els.placeholder.hidden = true;
    if (!state.streamAttached) {
      state.streamAttached = true;
      els.stream.src = `/api/stream?t=${Date.now()}`;
    }
  } else if (s.state === "paused") {
    pill.classList.add("pill-paused");
    pill.textContent = "Paused";
    setRunningUI(false, false, true);
    els.stream.hidden = false;
    els.placeholder.hidden = true;
    if (!state.streamAttached) {
      state.streamAttached = true;
      els.stream.src = `/api/stream?t=${Date.now()}`;
    }
    if (s.source_label) {
      els.runStatusLine.textContent = `Paused: ${s.source_label} · ${s.weights_label}`;
    }
  } else if (s.state === "error") {
    pill.classList.add("pill-error");
    pill.textContent = "Error";
    setRunningUI(false);
    detachStream();
    setPlaceholderText("No run active", "Pick a source and weights, then press Start run.");
    showError(s.error || "The run failed. Check the server log for details.");
  } else if (s.state === "stopped") {
    pill.classList.add("pill-stopped");
    pill.textContent = "Stopped";
    setRunningUI(false);
    detachStream();
    setPlaceholderText("No run active", "Pick a source and weights, then press Start run.");
    els.runStatusLine.textContent = s.saved_video
      ? `Run stopped. Video saved to ${s.saved_video}.`
      : "Run stopped.";
  } else {
    pill.classList.add("pill-idle");
    pill.textContent = "Idle";
    setRunningUI(false);
    detachStream();
    setPlaceholderText("No run active", "Pick a source and weights, then press Start run.");
  }

  els.elapsed.textContent = fmtElapsed(s.elapsed_s);
  els.statDisplayFps.textContent = s.display_fps ? s.display_fps.toFixed(1) : "—";
  els.statDetectFps.textContent = s.detect_fps ? s.detect_fps.toFixed(1) : "—";
  els.statFrames.textContent = s.frames || "—";
  els.statDetections.textContent = s.detections;
  els.statConfirmed.textContent = s.confirmed;
  els.statSnapshots.textContent = s.snapshots;

  // Non-fatal problems (Intel GPU fallback, failed recording) ride on
  // the status line until the next run clears them.
  if (s.warning) {
    els.runStatusLine.textContent = `Warning: ${s.warning}`;
  }

  const alerting = state.running && s.confirmed > 0;
  if (alerting) {
    state.lastAlertAt = Date.now();
    els.alertText.textContent =
      `Confirmed threat${s.confirmed > 1 ? "s" : ""}: ${s.confirmed} active — snapshot saved`;
  }
  const latched = Date.now() - state.lastAlertAt < ALERT_LATCH_MS;
  els.alertBanner.hidden = !(alerting || latched);
  if (latched && !alerting) {
    els.alertText.textContent = "Confirmed threat — snapshot saved";
  }

  if (s.snapshots > state.lastSnapshotCount) {
    state.lastSnapshotCount = s.snapshots;
    loadSnapshots().catch(() => {});
    if ($("opt-sound").checked) {
      ensureAudio();
      playSiren();
    }
  }
}

async function pollStatus(initial = false) {
  if (statusOrder.command || state.serverDown) return;
  const request = beginStatusRequest();
  try {
    const s = await api("/api/run/status");
    if (!acceptStatus(request)) return;
    state.pollFailures = 0;
    els.backendBanner.hidden = true;
    if (initial) state.lastSnapshotCount = s.snapshots;
    applyStatus(s);
  } catch (_) {
    if (!acceptStatus(request)) return;
    state.pollFailures += 1;
    if (state.pollFailures >= 2) els.backendBanner.hidden = false;
  }
}

async function runCommand(path, options, onError = () => {}) {
  const request = beginStatusRequest(true);
  try {
    const status = await api(path, { method: "POST", ...options });
    if (acceptStatus(request)) applyStatus(status);
  } catch (err) {
    if (!acceptStatus(request)) return;
    onError();
    showError(err.message);
  } finally {
    if (statusOrder.command === request) statusOrder.command = null;
  }
}

let pollTimer = null;

function schedulePoll() {
  // Chain with setTimeout instead of setInterval: a slow status
  // response must not overlap the next poll and apply out of order.
  pollTimer = setTimeout(async () => {
    await pollStatus();
    if (!state.serverDown) schedulePoll();
  }, 200);
}

els.runForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  ensureAudio();
  showError("");
  const sourceType = els.runForm.querySelector('input[name="source-type"]:checked').value;
  const body = {
    source_type: sourceType,
    source: sourceType === "webcam" ? els.webcamIndex.value : els.videoSelect.value,
    weights_id: els.weightsSelect.value,
    conf_gun: Number($("conf-gun").value),
    conf_knife: Number($("conf-knife").value),
    imgsz: Number($("imgsz").value),
    min_hits: Number($("min-hits").value),
    confirm_window_s: Number($("confirm-window").value),
    confirm_min_span_s: Number($("confirm-min-span").value),
    loop: $("opt-loop").checked,
    hide_unconfirmed: $("opt-hide").checked,
    save_video: $("opt-save").checked,
    record_raw: $("opt-raw").checked,
  };
  state.lastSnapshotCount = 0;
  applyStatus({
    state: "starting",
    elapsed_s: 0,
    display_fps: 0,
    detect_fps: 0,
    frames: 0,
    detections: 0,
    confirmed: 0,
    snapshots: 0,
  });
  await runCommand("/api/run/start", {
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }, () => {
    els.runStatusLine.textContent = "";
    setRunningUI(false);
  });
});

els.btnPause.addEventListener("click", async () => {
  els.btnPause.disabled = true;
  const endpoint = state.paused ? "/api/run/resume" : "/api/run/pause";
  await runCommand(endpoint, {}, () => {
    els.btnPause.disabled = !(state.running || state.paused);
  });
});

els.btnStop.addEventListener("click", async () => {
  state.cancelRequested = true;
  showStopping();
  await runCommand("/api/run/stop", {}, () => {
    state.cancelRequested = false;
    els.btnStop.disabled = false;
  });
});

// --- server shutdown ----------------------------------------------------

els.btnShutdown.addEventListener("click", async () => {
  if (!window.confirm("Stop the demo server? The console will stop responding. Start it again from the terminal when you need it.")) return;
  els.btnShutdown.disabled = true;
  const request = beginStatusRequest(true);
  try {
    await api("/api/server/shutdown", { method: "POST" });
    if (!acceptStatus(request)) return;
    state.serverDown = true;
    if (pollTimer !== null) clearTimeout(pollTimer);
    setRunningUI(false);
    els.btnShutdown.disabled = true;
    els.backendBanner.textContent = "Server stopped — start it again from the terminal to demo again.";
    els.backendBanner.hidden = false;
    els.runStatusLine.textContent = "Server stopped.";
  } catch (err) {
    if (!acceptStatus(request)) return;
    showError(err.message);
    els.btnShutdown.disabled = false;
  } finally {
    if (statusOrder.command === request) statusOrder.command = null;
  }
});

// --- source type toggle -------------------------------------------------

els.runForm.querySelectorAll('input[name="source-type"]').forEach((radio) => {
  radio.addEventListener("change", () => {
    const isVideo = els.runForm.querySelector('input[name="source-type"]:checked').value === "video";
    els.videoSelect.disabled = !isVideo || els.videoSelect.options.length === 0;
    els.webcamIndex.disabled = isVideo;
    syncDeleteVideoButton();
  });
});

els.videoSelect.addEventListener("change", syncDeleteVideoButton);

els.btnDeleteVideo.addEventListener("click", async () => {
  const name = els.videoSelect.value;
  if (!name || !name.startsWith("uploads/")) return;
  if (!window.confirm(`Delete uploaded video "${name}"?`)) return;
  els.btnDeleteVideo.disabled = true;
  try {
    const encoded = name.split("/").map(encodeURIComponent).join("/");
    const res = await api(`/api/sources/${encoded}`, { method: "DELETE" });
    await loadSources();
    els.uploadStatus.textContent = `Deleted ${res.deleted}.`;
  } catch (err) {
    showError(err.message);
    syncDeleteVideoButton();
  }
});

// --- upload -------------------------------------------------------------

els.uploadInput.addEventListener("change", async () => {
  const file = els.uploadInput.files[0];
  if (!file) return;
  els.uploadStatus.textContent = `Uploading ${file.name}…`;
  const form = new FormData();
  form.append("file", file);
  try {
    const res = await fetch("/api/upload", { method: "POST", body: form });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Upload failed (${res.status}).`);
    }
    const saved = await res.json();
    await loadSources();
    els.videoSelect.value = saved.name;
    syncDeleteVideoButton();
    els.uploadStatus.textContent = `Uploaded ${saved.name}.`;
  } catch (err) {
    els.uploadStatus.textContent = err.message;
  } finally {
    els.uploadInput.value = "";
  }
});

// --- snapshots ----------------------------------------------------------

els.btnClearSnapshots.addEventListener("click", async () => {
  if (!window.confirm("Delete all snapshots?")) return;
  try {
    const res = await api("/api/snapshots/clear", { method: "POST" });
    state.lastSnapshotCount = 0;
    els.runStatusLine.textContent = `Removed ${res.removed} snapshot(s).`;
    await loadSnapshots();
  } catch (err) {
    showError(err.message);
  }
});

els.snapshotClose.addEventListener("click", () => els.dialog.close());
els.dialog.addEventListener("click", (event) => {
  if (event.target === els.dialog) els.dialog.close();
});

// --- fullscreen ---------------------------------------------------------

els.btnFullscreen.addEventListener("click", () => {
  if (document.fullscreenElement) {
    document.exitFullscreen().catch(() => {});
  } else {
    els.videoPanel.requestFullscreen().catch(() => {});
  }
});
document.addEventListener("fullscreenchange", () => {
  els.btnFullscreen.textContent = document.fullscreenElement ? "Exit fullscreen" : "Fullscreen";
});

// --- init -----------------------------------------------------------------

(async function init() {
  try {
    await Promise.all([loadSources(), loadWeights(), loadSnapshots(), loadDefaults()]);
    // applyStatus attaches the stream when the state is running, so a
    // page reloaded mid-run reattaches through the same code path.
    await pollStatus(true);
  } catch (err) {
    showError(`Could not reach the backend: ${err.message}`);
    els.backendBanner.hidden = false;
  }
  schedulePoll();
  // Snapshots can also appear without a status change (older runs); refresh rarely.
  setInterval(() => { if (!state.running) loadSnapshots().catch(() => {}); }, 10000);
})();
