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
let uploadedImageEl = null;
let cameraStream = null;
let facingMode = 'environment';

const MODEL_META = {
  models: {
    mnist: {
      file: 'onnx_models/mnist_cnn.onnx',
      labels: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
    },
    emnist_balanced: {
      file: 'onnx_models/emnist_balanced_cnn.onnx',
      labels: [
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
        'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
        'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'd', 'e',
        'f', 'g', 'h', 'n', 'q', 'r', 't',
      ],
    },
    crnn_word: {
      file: 'onnx_models/crnn_word.onnx',
      idx_to_char: {
        1: '0', 2: '1', 3: '2', 4: '3', 5: '4', 6: '5', 7: '6', 8: '7', 9: '8', 10: '9',
        11: 'A', 12: 'B', 13: 'C', 14: 'D', 15: 'E', 16: 'F', 17: 'G', 18: 'H', 19: 'I', 20: 'J',
        21: 'K', 22: 'L', 23: 'M', 24: 'N', 25: 'O', 26: 'P', 27: 'Q', 28: 'R', 29: 'S', 30: 'T',
        31: 'U', 32: 'V', 33: 'W', 34: 'X', 35: 'Y', 36: 'Z', 37: 'a', 38: 'b', 39: 'c', 40: 'd',
        41: 'e', 42: 'f', 43: 'g', 44: 'h', 45: 'i', 46: 'j', 47: 'k', 48: 'l', 49: 'm', 50: 'n',
        51: 'o', 52: 'p', 53: 'q', 54: 'r', 55: 's', 56: 't', 57: 'u', 58: 'v', 59: 'w', 60: 'x',
        61: 'y', 62: 'z', 63: ' ',
      },
    },
  },
};

const ortSessions = {};

async function fetchModelBytes(relPath) {
  const candidates = [relPath, 'web/' + relPath, '../' + relPath];
  const tried = [];
  for (const url of candidates) {
    try {
      const res = await fetch(url);
      if (res.ok) {
        return new Uint8Array(await res.arrayBuffer());
      }
      tried.push(`${url} (HTTP ${res.status})`);
    } catch (e) {
      tried.push(`${url} (${e.message})`);
    }
  }
  throw new Error(`Model file not found. Tried: ${tried.join(', ')}`);
}

async function getSession(modelKey) {
  if (ortSessions[modelKey]) return ortSessions[modelKey];
  if (window.location.protocol === 'file:') {
    throw new Error('Browsers block loading .onnx models from file://. Open via GitHub Pages (https://) or run start_app.bat.');
  }
  if (typeof ort === 'undefined') {
    throw new Error('ONNX Runtime Web failed to load. Check your internet connection.');
  }
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  ort.env.wasm.numThreads = 1;

  const info = MODEL_META.models[modelKey];
  if (!info) throw new Error(`Unknown model: ${modelKey}`);
  statusPill.textContent = 'Loading Model';
  predNote.textContent = 'Loading neural network in browser...';
  const modelBytes = await fetchModelBytes(info.file);
  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ['wasm'],
  });
  ortSessions[modelKey] = { session, info };
  return ortSessions[modelKey];
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > maxVal) maxVal = logits[i];
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < exps.length; i++) exps[i] /= sum;
  return exps;
}

function ctcGreedyDecode(logProbs, timeSteps, numClasses, idxToChar) {
  let prevId = 0;
  const chars = [];
  const confs = [];
  let runProbs = [];

  for (let t = 0; t < timeSteps; t++) {
    const off = t * numClasses;
    let bestId = 0;
    let bestLp = logProbs[off];
    for (let c = 1; c < numClasses; c++) {
      if (logProbs[off + c] > bestLp) {
        bestLp = logProbs[off + c];
        bestId = c;
      }
    }
    const prob = Math.exp(bestLp);
    if (bestId === 0) {
      if (prevId !== 0 && runProbs.length > 0) {
        confs.push(runProbs.reduce((a, b) => a + b, 0) / runProbs.length);
        runProbs = [];
      }
      prevId = 0;
      continue;
    }
    if (bestId !== prevId) {
      if (prevId !== 0 && runProbs.length > 0) {
        confs.push(runProbs.reduce((a, b) => a + b, 0) / runProbs.length);
      }
      chars.push(idxToChar[String(bestId)] || '?');
      runProbs = [prob];
    } else {
      runProbs.push(prob);
    }
    prevId = bestId;
  }
  if (prevId !== 0 && runProbs.length > 0) {
    confs.push(runProbs.reduce((a, b) => a + b, 0) / runProbs.length);
  }
  const text = chars.join('').trim();
  const meanConf = confs.length > 0 ? confs.reduce((a, b) => a + b, 0) / confs.length : 0;
  return { text, confidence: meanConf };
}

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
  if (strokesHistory.length > 25) strokesHistory.shift();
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
  uploadedImageEl = null;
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
  uploadedImageEl = null;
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
    const img = new Image();
    img.onload = () => {
      uploadedImageEl = img;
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
  const source = uploadedImageEl || canvas;

  statusPill.textContent = 'Processing';
  predNote.textContent = 'Analyzing input in browser...';

  try {
    if (mode === 'mnist' || mode === 'emnist_balanced') {
      const prep = InkPreprocess.prepareSingleChar(source, deskew);
      if (prep.empty) {
        statusPill.textContent = 'No Input';
        predText.textContent = '—';
        predNote.textContent = 'No handwriting detected. Draw on the canvas or upload an image.';
        detailsArea.innerHTML = '';
        previewArea.innerHTML = '';
        return;
      }

      const { session, info } = await getSession(mode);
      const tensorData = InkPreprocess.patchToNormTensor(prep.patch28);
      const tensor = new ort.Tensor('float32', tensorData, [1, 1, 28, 28]);
      const outputs = await session.run({ input: tensor });
      const probs = softmax(outputs.logits.data);

      const indexed = Array.from(probs, (p, i) => ({ label: info.labels[i], probability: p }));
      indexed.sort((a, b) => b.probability - a.probability);
      const top5 = indexed.slice(0, 5);

      statusPill.textContent = 'Done';
      predText.textContent = top5[0].label;
      predNote.textContent = certaintySummary(top5[0].probability);

      let detailsHtml = '<div class="details-title">Ranked Candidates</div>';
      top5.forEach((item) => {
        const pct = (item.probability * 100).toFixed(1);
        const barWidth = Math.max(4, Math.min(100, Math.round(item.probability * 100)));
        detailsHtml += `
          <div class="guess-row">
            <div class="guess-char">${item.label}</div>
            <div class="guess-track"><div class="guess-fill" style="width:${barWidth}%"></div></div>
            <div class="guess-tag">${pct}%</div>
          </div>`;
      });
      detailsArea.innerHTML = detailsHtml;

      const prevUrl = InkPreprocess.patch28ToDataUrl(prep.patch28);
      previewArea.innerHTML = `
        <div class="details-title">Processed Input Preview</div>
        <img class="preview-img" src="${prevUrl}" alt="Processed preview" />`;
      return;
    }

    if (mode === 'segmented_mnist' || mode === 'segmented_emnist') {
      const baseKey = mode === 'segmented_mnist' ? 'mnist' : 'emnist_balanced';
      const seg = InkPreprocess.segmentCharacters(source, deskew);
      if (seg.chars.length === 0) {
        statusPill.textContent = 'No Input';
        predText.textContent = '—';
        predNote.textContent = 'No handwriting detected. Draw on the canvas or upload an image.';
        detailsArea.innerHTML = '';
        previewArea.innerHTML = '';
        return;
      }

      const { session, info } = await getSession(baseKey);
      const n = seg.chars.length;
      const batch = new Float32Array(n * 784);
      for (let i = 0; i < n; i++) {
        batch.set(InkPreprocess.patchToNormTensor(seg.chars[i].patch28), i * 784);
      }
      const tensor = new ort.Tensor('float32', batch, [n, 1, 28, 28]);
      const outputs = await session.run({ input: tensor });
      const logitsAll = outputs.logits.data;
      const numClasses = info.labels.length;

      let textOut = '';
      let prevLine = 0;
      const confs = [];
      const charTiles = [];

      for (let i = 0; i < n; i++) {
        const slice = logitsAll.subarray(i * numClasses, (i + 1) * numClasses);
        const probs = softmax(slice);
        let bestIdx = 0;
        for (let c = 1; c < numClasses; c++) if (probs[c] > probs[bestIdx]) bestIdx = c;
        const ch = info.labels[bestIdx];
        const conf = probs[bestIdx];

        if (i > 0 && seg.chars[i].lineIdx > prevLine) textOut += '\n';
        else if (seg.chars[i].spaceBefore) textOut += ' ';
        textOut += ch;
        prevLine = seg.chars[i].lineIdx;
        confs.push(conf);

        charTiles.push({
          char: ch,
          confidence: conf,
          patchUrl: InkPreprocess.patch28ToDataUrl(seg.chars[i].patch28),
        });
      }

      const meanConf = confs.reduce((a, b) => a + b, 0) / confs.length;
      statusPill.textContent = 'Done';
      predText.textContent = textOut || '""';
      predNote.textContent = certaintySummary(meanConf);

      let detailsHtml = `<div class="details-title">Segmented Characters (${charTiles.length})</div><div class="tiles-grid">`;
      for (const tile of charTiles) {
        detailsHtml += `
          <div class="tile-card">
            <img src="${tile.patchUrl}" alt="${tile.char}" />
            <div class="tile-char">${tile.char}</div>
            <div class="tile-score">${Math.round(tile.confidence * 100)}%</div>
          </div>`;
      }
      detailsHtml += '</div>';
      detailsArea.innerHTML = detailsHtml;

      const prevUrl = InkPreprocess.segmentedPreviewDataUrl(seg.binary, seg.width, seg.height, seg.chars);
      previewArea.innerHTML = `
        <div class="details-title">Processed Input Preview</div>
        <img class="preview-img" src="${prevUrl}" alt="Processed preview" />`;
      return;
    }

    // CRNN Words & Sentences mode
    const strips = InkPreprocess.prepareCrnnStrips(source);
    if (strips.length === 0) {
      statusPill.textContent = 'No Input';
      predText.textContent = '—';
      predNote.textContent = 'No handwriting detected. Draw on the canvas or upload an image.';
      detailsArea.innerHTML = '';
      previewArea.innerHTML = '';
      return;
    }

    const { session, info } = await getSession('crnn_word');
    const lineTexts = [];
    const lineConfs = [];

    for (const s of strips) {
      const norm = InkPreprocess.stripToNormTensor(s.strip01);
      const tensor = new ort.Tensor('float32', norm, [1, 1, 32, s.width]);
      const outputs = await session.run({ input: tensor });
      const [tSteps, , numClasses] = outputs.log_probs.dims;
      const decoded = ctcGreedyDecode(outputs.log_probs.data, tSteps, numClasses, info.idx_to_char);
      lineTexts.push(decoded.text);
      lineConfs.push(decoded.confidence);
    }

    const meanConf = lineConfs.reduce((a, b) => a + b, 0) / lineConfs.length;
    statusPill.textContent = 'Done';
    predText.textContent = lineTexts.join('\n') || '""';
    predNote.textContent = certaintySummary(meanConf);
    detailsArea.innerHTML = '';

    const prevUrl = InkPreprocess.stripPreviewDataUrl(strips);
    previewArea.innerHTML = `
      <div class="details-title">Processed Input Preview</div>
      <img class="preview-img" src="${prevUrl}" alt="Processed preview" />`;
  } catch (err) {
    statusPill.textContent = 'Error';
    predNote.textContent = err.message || 'Browser inference failed.';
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
    predNote.textContent = 'Camera is not supported in this browser — try Upload Image instead.';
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
  const sx = Math.round(vw * 0.10);
  const sy = Math.round(vh * 0.14);
  const sw = Math.round(vw * 0.80);
  const sh = Math.round(vh * 0.72);

  const snap = document.createElement('canvas');
  snap.width = sw;
  snap.height = sh;
  snap.getContext('2d').drawImage(cameraVideo, sx, sy, sw, sh, 0, 0, sw, sh);

  const img = new Image();
  img.onload = () => {
    uploadedImageEl = img;
    drawImageOntoPad(img);
    closeCameraModal();
    runPredict();
  };
  img.src = snap.toDataURL('image/png');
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
