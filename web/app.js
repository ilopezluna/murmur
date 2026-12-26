(() => {
  const TOKEN_KEY = "murmur_api_token";
  const audioBlobCache = new Map();

  let selectedDate = toLocalDateInput(new Date());
  let speakerFilter = null;
  let knownSpeakers = [];
  let currentClips = [];
  let activeDialogContext = null;

  const statusEl = document.getElementById("status");
  const tokenPanel = document.getElementById("token-panel");
  const tokenInput = document.getElementById("token-input");
  const tokenToggle = document.getElementById("token-toggle");
  const tokenSave = document.getElementById("token-save");
  const dateInput = document.getElementById("date-input");
  const prevBtn = document.getElementById("prev-day");
  const nextBtn = document.getElementById("next-day");
  const refreshBtn = document.getElementById("refresh-btn");
  const filterBar = document.getElementById("speaker-filter");
  const clipsList = document.getElementById("clips-list");

  const dialog = document.getElementById("label-dialog");
  const labelForm = document.getElementById("label-form");
  const dialogTitle = document.getElementById("dialog-title");
  const dialogSubtitle = document.getElementById("dialog-subtitle");
  const existingSpeakersEl = document.getElementById("existing-speakers");
  const speakerNameInput = document.getElementById("speaker-name-input");
  const dialogCancel = document.getElementById("dialog-cancel");

  function getToken() {
    return (localStorage.getItem(TOKEN_KEY) || "").trim();
  }

  function setStatus(msg) {
    statusEl.textContent = msg;
  }

  function toLocalDateInput(d) {
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    return `${y}-${m}-${day}`;
  }

  function shiftDate(isoDate, deltaDays) {
    const [y, m, d] = isoDate.split("-").map(Number);
    const dt = new Date(y, m - 1, d + deltaDays);
    return toLocalDateInput(dt);
  }

  function tzOffsetMinutesForDate(isoDate) {
    const [y, m, d] = isoDate.split("-").map(Number);
    return -new Date(y, m - 1, d, 0, 0, 0).getTimezoneOffset();
  }

  function formatTime(isoUtc) {
    const dt = new Date(isoUtc);
    return Number.isNaN(dt.getTime())
      ? isoUtc
      : dt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function formatDuration(ms) {
    if (ms == null) return "";
    const secs = Math.round(Math.max(0, ms) / 1000);
    const mins = Math.floor(secs / 60);
    const rem = secs % 60;
    return mins > 0 ? `${mins}m ${rem}s` : `${rem}s`;
  }

  function formatSize(bytes) {
    if (bytes >= 1048576) return `${(bytes / 1048576).toFixed(1)} MB`;
    if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`;
    return `${bytes} B`;
  }

  async function apiFetch(path, options = {}) {
    const token = getToken();
    if (!token) {
      tokenPanel.classList.remove("hidden");
      throw new Error("Set your API token first");
    }
    const headers = new Headers(options.headers || {});
    headers.set("Authorization", `Bearer ${token}`);
    const res = await fetch(path, { ...options, headers });
    if (res.status === 401) {
      tokenPanel.classList.remove("hidden");
      throw new Error("Unauthorized — check API token");
    }
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const body = await res.json();
        if (body.error) detail = body.error;
      } catch (_) {}
      throw new Error(detail);
    }
    return res;
  }

  async function loadAudioBlobUrl(clipId) {
    if (audioBlobCache.has(clipId)) return audioBlobCache.get(clipId);
    const res = await apiFetch(`/api/clips/${encodeURIComponent(clipId)}/audio`);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    audioBlobCache.set(clipId, url);
    return url;
  }

  async function loadSpeakers() {
    try {
      const res = await apiFetch("/api/speakers");
      knownSpeakers = await res.json();
      renderSpeakerFilter();
    } catch (_) {
      knownSpeakers = [];
    }
  }

  async function loadDay() {
    dateInput.value = selectedDate;
    nextBtn.disabled = selectedDate >= toLocalDateInput(new Date());

    if (!getToken()) {
      tokenPanel.classList.remove("hidden");
      clipsList.innerHTML = '<div class="empty">Enter your <code>MURMUR_API_TOKEN</code> above to load clips.</div>';
      return;
    }

    setStatus("Loading...");
    try {
      const tz = tzOffsetMinutesForDate(selectedDate);
      const [clipsRes] = await Promise.all([
        apiFetch(`/api/clips?date=${encodeURIComponent(selectedDate)}&tz_offset_minutes=${tz}`),
        loadSpeakers(),
      ]);
      currentClips = await clipsRes.json();
      renderClips();
      setStatus(`${currentClips.length} clip(s)`);
    } catch (err) {
      setStatus(err.message);
    }
  }

  function renderSpeakerFilter() {
    filterBar.innerHTML = "";
    if (!knownSpeakers.length) return;

    const allChip = document.createElement("button");
    allChip.type = "button";
    allChip.className = `chip ${speakerFilter === null ? "active" : ""}`;
    allChip.textContent = "All";
    allChip.onclick = () => {
      speakerFilter = null;
      renderSpeakerFilter();
      renderClips();
    };
    filterBar.appendChild(allChip);

    for (const sp of knownSpeakers) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `chip ${speakerFilter === sp.name ? "active" : ""}`;
      chip.textContent = `${sp.name} (${sp.sample_count})`;
      chip.onclick = () => {
        speakerFilter = speakerFilter === sp.name ? null : sp.name;
        renderSpeakerFilter();
        renderClips();
      };
      filterBar.appendChild(chip);
    }
  }

  function renderClips() {
    clipsList.innerHTML = "";
    const filtered = speakerFilter
      ? currentClips.filter((c) => (c.participants || []).some((p) => p.speaker_label === speakerFilter))
      : currentClips;

    if (!filtered.length) {
      clipsList.innerHTML = `<div class="empty">No audio clips for ${selectedDate}.</div>`;
      return;
    }

    for (const clip of filtered) {
      const card = document.createElement("article");
      card.className = "clip-card";

      const header = document.createElement("div");
      header.className = "clip-header";

      const timeEl = document.createElement("span");
      timeEl.className = "clip-time";
      timeEl.textContent = formatTime(clip.captured_at);

      const metaParts = [formatDuration(clip.duration_ms), formatSize(clip.size_bytes)].filter(Boolean);
      const metaEl = document.createElement("span");
      metaEl.className = "clip-meta";
      metaEl.textContent = metaParts.join(" · ");

      header.append(timeEl, metaEl);
      card.appendChild(header);

      const partsRow = document.createElement("div");
      partsRow.className = "participants";
      const participants = clip.participants || [];
      if (!participants.length) {
        const pending = document.createElement("span");
        pending.className = "clip-meta";
        pending.textContent = "No speakers detected yet";
        partsRow.appendChild(pending);
      } else {
        for (const p of participants) {
          const isUnknown = p.speaker_label.startsWith("Unknown #");
          const chip = document.createElement("button");
          chip.type = "button";
          chip.className = `chip ${!isUnknown ? "labeled" : p.suggested_name ? "suggested" : ""}`;
          chip.textContent = p.suggested_name
            ? `${p.speaker_label} (${p.suggested_name}?)`
            : p.speaker_label;
          chip.onclick = () => openLabelDialog(clip, p);
          partsRow.appendChild(chip);
        }
      }
      card.appendChild(partsRow);

      const audioRow = document.createElement("div");
      audioRow.className = "clip-audio-row";

      const playBtn = document.createElement("button");
      playBtn.type = "button";
      playBtn.className = "btn";
      playBtn.textContent = "Play";
      playBtn.onclick = async () => {
        playBtn.disabled = true;
        playBtn.textContent = "Loading...";
        try {
          const blobUrl = await loadAudioBlobUrl(clip.id);
          const audio = document.createElement("audio");
          audio.controls = true;
          audio.autoplay = true;
          audio.src = blobUrl;
          playBtn.replaceWith(audio);
        } catch (err) {
          playBtn.disabled = false;
          playBtn.textContent = "Play";
          setStatus(err.message);
        }
      };

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-danger";
      delBtn.textContent = "Delete";
      delBtn.onclick = async () => {
        if (!confirm(`Delete clip recorded at ${formatTime(clip.captured_at)}?`)) return;
        try {
          await apiFetch(`/api/clips/${encodeURIComponent(clip.id)}`, { method: "DELETE" });
          audioBlobCache.delete(clip.id);
          await loadDay();
        } catch (err) {
          setStatus(err.message);
        }
      };

      audioRow.append(playBtn, delBtn);
      card.appendChild(audioRow);
      clipsList.appendChild(card);
    }
  }

  function openLabelDialog(clip, participant) {
    activeDialogContext = { clip, participant };
    const isUnknown = participant.speaker_label.startsWith("Unknown #");
    dialogTitle.textContent = isUnknown
      ? `Label ${participant.speaker_label}`
      : `Edit ${participant.speaker_label}`;
    dialogSubtitle.textContent = participant.suggested_name
      ? `Suggested match: ${participant.suggested_name} (${Math.round(participant.confidence * 100)}%)`
      : `Clip at ${formatTime(clip.captured_at)}`;

    speakerNameInput.value = participant.suggested_name || (isUnknown ? "" : participant.speaker_label);
    const defaultScope = isUnknown ? "cluster" : "clip";
    for (const radio of labelForm.querySelectorAll('input[name="scope"]')) {
      radio.checked = radio.value === defaultScope;
    }

    existingSpeakersEl.innerHTML = "";
    for (const sp of knownSpeakers) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip labeled";
      chip.textContent = sp.name;
      chip.onclick = () => {
        speakerNameInput.value = sp.name;
      };
      existingSpeakersEl.appendChild(chip);
    }

    dialog.showModal();
    speakerNameInput.focus();
  }

  labelForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!activeDialogContext) return;
    const name = speakerNameInput.value.trim();
    if (!name) return;

    const scope = labelForm.querySelector('input[name="scope"]:checked')?.value || "cluster";
    const { clip, participant } = activeDialogContext;
    dialog.close();

    try {
      if (scope === "cluster") {
        await apiFetch(`/api/speakers/${encodeURIComponent(participant.speaker_id)}/label`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name }),
        });
      } else {
        await apiFetch(
          `/api/clips/${encodeURIComponent(clip.id)}/participants/${participant.id}`,
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name }),
          },
        );
      }
      setStatus(`Saved "${name}"`);
      await loadDay();
    } catch (err) {
      setStatus(err.message);
    }
  });

  dialogCancel.onclick = () => dialog.close();
  tokenToggle.onclick = () => tokenPanel.classList.toggle("hidden");
  tokenSave.onclick = () => {
    localStorage.setItem(TOKEN_KEY, tokenInput.value.trim());
    tokenPanel.classList.add("hidden");
    loadDay();
  };

  prevBtn.onclick = () => {
    selectedDate = shiftDate(selectedDate, -1);
    loadDay();
  };
  nextBtn.onclick = () => {
    selectedDate = shiftDate(selectedDate, 1);
    loadDay();
  };
  dateInput.onchange = () => {
    if (dateInput.value) {
      selectedDate = dateInput.value;
      loadDay();
    }
  };
  refreshBtn.onclick = () => loadDay();

  tokenInput.value = getToken();
  loadDay();
})();
