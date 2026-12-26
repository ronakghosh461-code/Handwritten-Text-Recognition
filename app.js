const API_BASE = window.location.protocol === 'file:' ? 'http://127.0.0.1:7861' : '';

const canvas = document.getElementById('pad');
const ctx = canvas.getContext('2d');
const brushInput = document.getElementById('brushSize');
const guidesChk = document.getElementById('guidesChk');
const padGuides = document.getElementById('padGuides');
const deskewChk = document.getElementById('deskewChk');
const dropZone = document.getElementById('dropZone');
const statusPill = document.getElementById('statusPill');
const predText = document.getElementById('predText');
const predNote = document.getElementById('predNote');
const detailsArea = document.getElementById('detailsArea');
const previewArea = document.getElementById('previewArea');
const copyBtn = document.getElementById('copyBtn');
const modeTabs = document.querySelectorAll('.mode-tab');
const cameraModal = document.getElementById('cameraModal');
const cameraVideo = document.getElementById('cameraVideo');
const cameraStatus = document.getElementById('cameraStatus');

let currentMode = 'segmented_emnist';
let isDrawing = false;
let lastPoint = null;
let strokesHistory = [];
let uploadedImageDataUrl = null;
let cameraStream = null;
let facingMode = 'environment';

function setMode(mode) {
  currentMode = mode;
  modeTabs.forEach((tab) => {
    const isActive = tab.getAttribute('data-mode') === mode;
    tab.classList.toggle('active', isActive);
    tab.setAttribute('aria-selected', isActive ? 'true' : 'false');
  });
}

function resetCanvasBackground() {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function saveSnapshot() {
  if (strokesHistory.length > 25) {
    strokesHistory.shift();
  }
  strokesHistory.push(canvas.toDataURL('image/png'));
}

function undoStroke() {
  if (strokesHistory.length <= 1) {
    clearPad();
    return;
  }
  strokesHistory.pop();
  const img = new Image();
  img.onload = () => {
    resetCanvasBackground();
    ctx.drawImage(img, 0, 0);
  };
  img.src = strokesHistory[strokesHistory.length - 1];
}

function clearPad() {
  resetCanvasBackground();
  strokesHistory = [];
  uploadedImageDataUrl = null;
  saveSnapshot();
  predText.textContent = '—';
  predNote.textContent = 'Canvas cleared. Ready for new input.';
  statusPill.textContent = 'Ready';
  detailsArea.innerHTML = '';
  previewArea.innerHTML = '';
}

function getCanvasPoint(evt) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const clientX = evt.touches ? evt.touches[0].clientX : evt.clientX;
  const clientY = evt.touches ? evt.touches[0].clientY : evt.clientY;
  return {
    x: (clientX - rect.left) * scaleX,
    y: (clientY - rect.top) * scaleY,
  };
}

function beginStroke(evt) {
  evt.preventDefault();
  uploadedImageDataUrl = null;
  isDrawing = true;
  lastPoint = getCanvasPoint(evt);
  ctx.strokeStyle = '#0f172a';
  ctx.fillStyle = '#0f172a';
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.lineWidth = parseInt(brushInput.value, 10);

  ctx.beginPath();
  ctx.arc(lastPoint.x, lastPoint.y, ctx.lineWidth / 2, 0, Math.PI * 2);
  ctx.fill();
}

function continueStroke(evt) {
  if (!isDrawing || !lastPoint) return;
  evt.preventDefault();
  const nextPoint = getCanvasPoint(evt);
  const midX = (lastPoint.x + nextPoint.x) / 2;
  const midY = (lastPoint.y + nextPoint.y) / 2;

  ctx.beginPath();
  ctx.moveTo(lastPoint.x, lastPoint.y);
  ctx.quadraticCurveTo(lastPoint.x, lastPoint.y, midX, midY);
  ctx.lineTo(nextPoint.x, nextPoint.y);
  ctx.stroke();

  lastPoint = nextPoint;
}

function finishStroke() {
  if (!isDrawing) return;
  isDrawing = false;
  lastPoint = null;
  saveSnapshot();
}

function drawImageOntoPad(img) {
  resetCanvasBackground();
  const pad = 20;
  const scale = Math.min(
    (canvas.width - pad * 2) / img.width,
    (canvas.height - pad * 2) / img.height
  );
  const w = img.width * scale;
  const h = img.height * scale;
  ctx.drawImage(img, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
  saveSnapshot();
}

function loadImageFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  const reader = new FileReader();
  reader.onload = () => {
    uploadedImageDataUrl = reader.result;
    const img = new Image();
    img.onload = () => {
      drawImageOntoPad(img);
      runPredict();
    };
    img.src = reader.result;
  };
  reader.readAsDataURL(file);
}

function certaintySummary(score) {
  const pct = Math.round(score * 100);
  if (score >= 0.85) return `${pct}% match — High clarity recognition.`;
  if (score >= 0.6) return `${pct}% match — Clear handwriting detected.`;
  return `${pct}% match — Low contrast or irregular strokes.`;
}

async function runPredict() {
  const mode = currentMode;
  const deskew = deskewChk.checked;
  const image_b64 = uploadedImageDataUrl || canvas.toDataURL('image/png');

  statusPill.textContent = 'Processing';
  predNote.textContent = 'Analyzing input...';

  try {
    const res = await fetch(API_BASE + '/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_b64, mode, deskew }),
    });
    const data = await res.json();

    if (data.error) {
      statusPill.textContent = 'Error';
      predText.textContent = '—';
      predNote.textContent = data.error;
      return;
    }

    if (data.empty) {
      statusPill.textContent = 'No Input';
      predText.textContent = '—';
      predNote.textContent = 'No handwriting detected. Draw on the canvas or upload an image.';
      detailsArea.innerHTML = '';
      previewArea.innerHTML = '';
      return;
    }

    const outputText = data.text !== undefined ? data.text : data.prediction;
    statusPill.textContent = 'Done';
    predText.textContent = outputText || '""';
    predNote.textContent = certaintySummary(data.confidence || 0);

    let detailsHtml = '';
    if (data.top_k && data.top_k.length) {
      detailsHtml += '<div class="details-title">Ranked Candidates</div>';
      data.top_k.forEach((item) => {
        const pct = (item.probability * 100).toFixed(1);
        const barWidth = Math.max(4, Math.min(100, Math.round(item.probability * 100)));
        detailsHtml += `
          <div class="guess-row">
            <div class="guess-char">${item.label}</div>
            <div class="guess-track"><div class="guess-fill" style="width:${barWidth}%"></div></div>
            <div class="guess-tag">${pct}%</div>
          </div>`;
      });
    } else if (data.chars && data.chars.length) {
      detailsHtml += `<div class="details-title">Segmented Characters (${data.chars.length})</div>`;
      detailsHtml += '<div class="tiles-grid">';
      for (const ch of data.chars) {
        const pct = Math.round(ch.confidence * 100);
        detailsHtml += `
          <div class="tile-card">
            <img src="data:image/png;base64,${ch.patch_b64}" alt="${ch.char}" />
            <div class="tile-char">${ch.char}</div>
            <div class="tile-score">${pct}%</div>
          </div>`;
      }
      detailsHtml += '</div>';
    }
    detailsArea.innerHTML = detailsHtml;

    if (data.preview_b64) {
      previewArea.innerHTML = `
        <div class="details-title">Processed Input Preview</div>
        <img class="preview-img" src="data:image/png;base64,${data.preview_b64}" alt="Cleaned handwriting preview" />`;
    } else {
      previewArea.innerHTML = '';
    }
  } catch (err) {
    statusPill.textContent = 'Offline';
    predNote.textContent = 'Could not reach the local server.';
  }
}

// Event Listeners
resetCanvasBackground();
saveSnapshot();

modeTabs.forEach((tab) => {
  tab.addEventListener('click', () => setMode(tab.getAttribute('data-mode')));
});

canvas.addEventListener('mousedown', beginStroke);
canvas.addEventListener('mousemove', continueStroke);
window.addEventListener('mouseup', finishStroke);

canvas.addEventListener('touchstart', beginStroke, { passive: false });
canvas.addEventListener('touchmove', continueStroke, { passive: false });
window.addEventListener('touchend', finishStroke);

document.getElementById('readBtn').addEventListener('click', runPredict);
document.getElementById('undoBtn').addEventListener('click', undoStroke);
document.getElementById('clearBtn').addEventListener('click', clearPad);

copyBtn.addEventListener('click', () => {
  const txt = predText.textContent.trim();
  if (!txt || txt === '—') return;
  navigator.clipboard?.writeText(txt);
  copyBtn.textContent = 'Copied!';
  setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1200);
});

guidesChk.addEventListener('change', () => {
  padGuides.classList.toggle('hidden', !guidesChk.checked);
});

document.getElementById('fileInput').addEventListener('change', (evt) => {
  loadImageFile(evt.target.files[0]);
});

dropZone.addEventListener('dragover', (evt) => {
  evt.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => {
  dropZone.classList.remove('drag-over');
});
dropZone.addEventListener('drop', (evt) => {
  evt.preventDefault();
  dropZone.classList.remove('drag-over');
  if (evt.dataTransfer.files && evt.dataTransfer.files[0]) {
    loadImageFile(evt.dataTransfer.files[0]);
  }
});

// Live Camera Support
function stopCameraStream() {
  if (cameraStream) {
    cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = null;
  }
  cameraVideo.srcObject = null;
}

async function openCameraModal() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    predNote.textContent = 'Camera is not supported in this browser — try Upload Photo instead.';
    return;
  }
  cameraModal.classList.remove('hidden');
  cameraStatus.textContent = 'Starting camera...';
  stopCameraStream();
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    cameraVideo.srcObject = cameraStream;
    cameraStatus.textContent = 'Camera active — position handwriting inside the frame.';
  } catch (err) {
    cameraStatus.textContent = 'Could not access camera. Please allow camera permission and try again.';
  }
}

function closeCameraModal() {
  stopCameraStream();
  cameraModal.classList.add('hidden');
}

function captureCameraFrame() {
  if (!cameraStream || !cameraVideo.videoWidth) {
    cameraStatus.textContent = 'Camera is still warming up...';
    return;
  }
  const vw = cameraVideo.videoWidth;
  const vh = cameraVideo.videoHeight;
  // Crop to match the dashed framing guide (inset: 14% top/bottom, 10% left/right)
  const sx = Math.round(vw * 0.10);
  const sy = Math.round(vh * 0.14);
  const sw = Math.round(vw * 0.80);
  const sh = Math.round(vh * 0.72);

  const snap = document.createElement('canvas');
  snap.width = sw;
  snap.height = sh;
  snap.getContext('2d').drawImage(cameraVideo, sx, sy, sw, sh, 0, 0, sw, sh);

  uploadedImageDataUrl = snap.toDataURL('image/png');
  const img = new Image();
  img.onload = () => {
    drawImageOntoPad(img);
    closeCameraModal();
    runPredict();
  };
  img.src = uploadedImageDataUrl;
}

document.getElementById('cameraBtn').addEventListener('click', openCameraModal);
document.getElementById('closeCameraBtn').addEventListener('click', closeCameraModal);
document.getElementById('captureBtn').addEventListener('click', captureCameraFrame);
document.getElementById('flipCameraBtn').addEventListener('click', () => {
  facingMode = facingMode === 'environment' ? 'user' : 'environment';
  openCameraModal();
});
cameraModal.addEventListener('click', (evt) => {
  if (evt.target === cameraModal) closeCameraModal();
});
window.addEventListener('keydown', (evt) => {
  if (evt.key === 'Escape' && !cameraModal.classList.contains('hidden')) {
    closeCameraModal();
  }
});
