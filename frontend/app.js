// ─── State ───────────────────────────────────────────────────────────────────
let stream = null;
let cameraActive = false;
let lastCapturedBlob = null;
let inferring = false;

const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');

// ─── Logging ─────────────────────────────────────────────────────────────────
function log(msg, isError = false) {
  const logBody = document.getElementById('logBody');
  const now = new Date();
  const ts = now.toTimeString().slice(0, 8);
  const entry = document.createElement('div');
  entry.className = 'log-entry' + (isError ? ' err' : '');
  entry.innerHTML = `<span class="ts">${ts}</span>${msg}`;
  logBody.appendChild(entry);
  logBody.scrollTop = logBody.scrollHeight;
}

function showToast(msg, isError = false) {
  const toast = document.getElementById('toast');
  toast.textContent = msg;
  toast.className = 'toast show' + (isError ? ' error' : '');
  setTimeout(() => toast.className = 'toast', 2800);
}

// ─── Server URL helper ────────────────────────────────────────────────────────
function getServerUrl() {
  return document.getElementById('serverUrl').value.trim().replace(/\/$/, '');
}

// ─── Health Check ─────────────────────────────────────────────────────────────
async function checkHealth() {
  const dot = document.getElementById('statusDot');
  const statusText = document.getElementById('statusText');
  dot.className = 'status-dot';
  statusText.textContent = 'checking...';
  log('Checking server connection...');
  try {
    const res = await fetch(`${getServerUrl()}/health`, { signal: AbortSignal.timeout(5000) });
    if (res.ok) {
      dot.className = 'status-dot online';
      statusText.textContent = 'connected';
      log('Server online ✓');
      showToast('Server connected');
    } else {
      throw new Error(`HTTP ${res.status}`);
    }
  } catch (e) {
    dot.className = 'status-dot error';
    statusText.textContent = 'offline';
    log(`Connection failed: ${e.message}`, true);
    showToast('Cannot reach server', true);
  }
}

// ─── Camera ───────────────────────────────────────────────────────────────────
async function toggleCamera() {
  if (cameraActive) {
    stopCamera();
  } else {
    await startCamera();
  }
}

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 960 } },
      audio: false
    });
    video.srcObject = stream;
    await video.play();

    // Match canvas size to video
    video.onloadedmetadata = () => {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    };

    cameraActive = true;
    document.getElementById('placeholder').style.display = 'none';
    document.getElementById('btnCamera').textContent = '■ Stop Camera';
    document.getElementById('btnCapture').disabled = false;
    document.getElementById('btnInfer').disabled = false;
    log('Camera started (rear-facing)');
  } catch (e) {
    log(`Camera error: ${e.message}`, true);
    showToast('Camera access denied', true);
  }
}

function stopCamera() {
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  video.srcObject = null;
  cameraActive = false;
  document.getElementById('placeholder').style.display = 'flex';
  document.getElementById('btnCamera').textContent = '▶ Start Camera';
  document.getElementById('btnCapture').disabled = true;
  document.getElementById('btnInfer').disabled = true;
  clearCanvas();
  log('Camera stopped');
}

function clearCanvas() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

// ─── Capture & Infer ─────────────────────────────────────────────────────────
async function captureAndInfer() {
  if (!cameraActive || inferring) return;
  inferring = true;

  const btn = document.getElementById('btnInfer');
  btn.innerHTML = '<div class="spinner"></div> Detecting...';
  btn.classList.add('loading');

  // Trigger scan animation
  const scanLine = document.getElementById('scanLine');
  scanLine.className = 'scan-line';
  void scanLine.offsetWidth; // reflow
  scanLine.className = 'scan-line active';

  // Draw current video frame to canvas
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  ctx.drawImage(video, 0, 0);

  // Convert to blob
  canvas.toBlob(async (blob) => {
    lastCapturedBlob = blob;
    log(`Captured frame (${Math.round(blob.size / 1024)}KB) — sending to cloud...`);

    try {
      const formData = new FormData();
      formData.append('file', blob, 'frame.jpg');

      const res = await fetch(`${getServerUrl()}/infer`, {
        method: 'POST',
        body: formData,
        signal: AbortSignal.timeout(15000)
      });

      if (!res.ok) throw new Error(`Server error: ${res.status}`);

      const data = await res.json();
      displayResults(data.detections);
      drawBoxes(data.detections);
      log(`Detected ${data.detections.length} object(s) in ${data.inference_time_ms}ms`);
      showToast(`${data.detections.length} object(s) detected`);

      // Enable feedback if we got results
      document.getElementById('btnFeedback').disabled = data.detections.length === 0;

    } catch (e) {
      log(`Inference failed: ${e.message}`, true);
      showToast('Inference failed', true);
      clearCanvas();
      // Redraw the captured frame without boxes on error
      ctx.drawImage(video, 0, 0);
    }

    btn.innerHTML = '⚡ DETECT OBJECTS';
    btn.classList.remove('loading');
    inferring = false;
  }, 'image/jpeg', 0.85);
}

// ─── Draw Bounding Boxes ──────────────────────────────────────────────────────
const COLORS = ['#00ff88', '#ff3366', '#ffaa00', '#00aaff', '#ff88ff', '#88ffff'];

function drawBoxes(detections) {
  // Redraw the video frame first (so boxes are on top of the frozen frame)
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  detections.forEach((det, i) => {
    const color = COLORS[i % COLORS.length];
    const [x1, y1, x2, y2] = det.bbox;
    const w = x2 - x1;
    const h = y2 - y1;

    // Box
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(x1, y1, w, h);

    // Label background
    const label = `${det.label} ${Math.round(det.confidence * 100)}%`;
    ctx.font = 'bold 14px Space Mono, monospace';
    const textW = ctx.measureText(label).width;
    ctx.fillStyle = color;
    ctx.fillRect(x1, y1 - 22, textW + 10, 22);

    // Label text
    ctx.fillStyle = '#000';
    ctx.fillText(label, x1 + 5, y1 - 6);

    // Corner accents
    const cornerLen = 12;
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    // TL
    ctx.beginPath(); ctx.moveTo(x1, y1 + cornerLen); ctx.lineTo(x1, y1); ctx.lineTo(x1 + cornerLen, y1); ctx.stroke();
    // TR
    ctx.beginPath(); ctx.moveTo(x2 - cornerLen, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + cornerLen); ctx.stroke();
    // BL
    ctx.beginPath(); ctx.moveTo(x1, y2 - cornerLen); ctx.lineTo(x1, y2); ctx.lineTo(x1 + cornerLen, y2); ctx.stroke();
    // BR
    ctx.beginPath(); ctx.moveTo(x2 - cornerLen, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2 - cornerLen, y2); ctx.stroke();
  });
}

// ─── Display Results List ─────────────────────────────────────────────────────
function displayResults(detections) {
  const list = document.getElementById('resultsList');
  const count = document.getElementById('resultCount');
  count.textContent = detections.length;

  if (detections.length === 0) {
    list.innerHTML = '<div class="empty-state">No objects detected</div>';
    return;
  }

  list.innerHTML = '';
  detections.forEach(det => {
    const pct = Math.round(det.confidence * 100);
    const barClass = pct >= 70 ? '' : pct >= 40 ? ' mid' : ' low';
    const item = document.createElement('div');
    item.className = 'result-item';
    item.innerHTML = `
      <span class="result-label">${det.label}</span>
      <div class="result-right">
        <div class="confidence-bar-wrap">
          <div class="confidence-bar${barClass}" style="width:${pct}%"></div>
        </div>
        <span class="confidence-pct">${pct}%</span>
      </div>`;
    list.appendChild(item);
  });
}

// ─── Feedback / Online Model Updating ────────────────────────────────────────
async function submitFeedback() {
  const label = document.getElementById('correctLabel').value.trim();
  if (!label) { showToast('Enter a label first', true); return; }
  if (!lastCapturedBlob) { showToast('No image captured yet', true); return; }

  const btn = document.getElementById('btnFeedback');
  btn.disabled = true;
  btn.textContent = '...';
  log(`Submitting feedback: label="${label}"`);

  try {
    const formData = new FormData();
    formData.append('file', lastCapturedBlob, 'frame.jpg');
    formData.append('label', label);

    const res = await fetch(`${getServerUrl()}/update`, {
      method: 'POST',
      body: formData,
      signal: AbortSignal.timeout(30000)
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    log(`Feedback accepted. ${data.message}`);
    showToast('Model updated ✓');
    document.getElementById('correctLabel').value = '';
  } catch (e) {
    log(`Feedback failed: ${e.message}`, true);
    showToast('Feedback failed', true);
  }

  btn.disabled = false;
  btn.textContent = 'Submit';
}

// ─── Init ─────────────────────────────────────────────────────────────────────
log('VisionEdge initialised. Configure server URL and check connection.');
checkHealth();