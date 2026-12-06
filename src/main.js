// Port web dari Trend-tiktok/gesture_effects.py
// Semua inferensi berjalan di browser lewat MediaPipe Tasks Vision (WASM + WebGL).

import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";

const MODEL_PATH = "/models/hand_landmarker.task";
const WASM_PATH = "/wasm";

// Sama persis dengan HAND_CONNECTIONS di versi Python.
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const LABELS = {
  rain: "Jempol ke bawah -> HUJAN",
  love: "Love -> LOVE",
  disco: "Rock -> DISKO",
};
const IDLE_LABEL = "Tunjukkan gestur: jempol bawah / love / rock";

// ---------------------------------------------------------------------------
// Geometri tangan (port 1:1 dari Python)
// Catatan: koordinat x dibalik agar cocok dengan video yang di-mirror via CSS.
// Refleksi tidak mengubah hasil deteksi gestur.
// ---------------------------------------------------------------------------

function px(lm, i, w, h) {
  return { x: (1 - lm[i].x) * w, y: lm[i].y * h };
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function fingerExtended(lm, tip, pip, w, h) {
  const wrist = px(lm, 0, w, h);
  return dist(px(lm, tip, w, h), wrist) > dist(px(lm, pip, w, h), wrist) * 1.05;
}

function handState(lm, w, h) {
  const pinkyMcp = px(lm, 17, w, h);
  const thumb = dist(px(lm, 4, w, h), pinkyMcp) > dist(px(lm, 3, w, h), pinkyMcp) * 1.05;
  return {
    thumb,
    index: fingerExtended(lm, 8, 6, w, h),
    middle: fingerExtended(lm, 12, 10, w, h),
    ring: fingerExtended(lm, 16, 14, w, h),
    pinky: fingerExtended(lm, 20, 18, w, h),
  };
}

function handSize(lm, w, h) {
  return dist(px(lm, 0, w, h), px(lm, 9, w, h));
}

function isThumbsDown(lm, w, h) {
  const s = handState(lm, w, h);
  const fingersFolded = !(s.index || s.middle || s.ring || s.pinky);
  const thumbTipY = px(lm, 4, w, h).y;
  const lowestOther = Math.max(...[0, 5, 9, 13, 17].map((i) => px(lm, i, w, h).y));
  return s.thumb && fingersFolded && thumbTipY > lowestOther;
}

function isRock(lm, w, h) {
  const s = handState(lm, w, h);
  return s.index && s.pinky && !s.middle && !s.ring;
}

function isFingerHeart(lm, w, h) {
  const s = handState(lm, w, h);
  const close = dist(px(lm, 4, w, h), px(lm, 8, w, h)) < handSize(lm, w, h) * 0.35;
  const othersFolded = !(s.middle || s.ring || s.pinky);
  return close && othersFolded;
}

function isTwoHandHeart(hands, w, h) {
  if (hands.length < 2) return false;
  const [a, b] = hands;
  const hs = (handSize(a, w, h) + handSize(b, w, h)) / 2;
  const thumbD = dist(px(a, 4, w, h), px(b, 4, w, h));
  const indexD = dist(px(a, 8, w, h), px(b, 8, w, h));
  const indexAbove =
    px(a, 8, w, h).y < px(a, 4, w, h).y && px(b, 8, w, h).y < px(b, 4, w, h).y;
  return thumbD < hs * 0.9 && indexD < hs * 0.9 && indexAbove;
}

function detectGesture(hands, w, h) {
  if (!hands.length) return null;
  for (const lm of hands) if (isRock(lm, w, h)) return "disco";
  for (const lm of hands) if (isThumbsDown(lm, w, h)) return "rain";
  if (isTwoHandHeart(hands, w, h)) return "love";
  for (const lm of hands) if (isFingerHeart(lm, w, h)) return "love";
  return null;
}

// ---------------------------------------------------------------------------
// Efek — port dari cv2 ke Canvas 2D. Warna OpenCV adalah BGR, jadi dibalik ke RGB.
// ---------------------------------------------------------------------------

const rainDrops = [];
const hearts = [];

function effectRain(ctx, w, h) {
  // tint: addWeighted(frame, 0.7, tint BGR(80,40,20), 0.3)
  ctx.fillStyle = "rgba(20, 40, 80, 0.3)";
  ctx.fillRect(0, 0, w, h);

  for (let i = 0; i < 15; i++) {
    rainDrops.push({
      x: Math.random() * w,
      y: randInt(-Math.floor(h / 4), 0),
      speed: randInt(18, 35),
      len: randInt(15, 32),
    });
  }

  ctx.strokeStyle = "rgb(160, 210, 255)"; // BGR(255,210,160)
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (const d of rainDrops) {
    d.y += d.speed;
    d.x -= 3;
    ctx.moveTo(d.x, d.y);
    ctx.lineTo(d.x + 3, d.y + d.len);
  }
  ctx.stroke();

  for (let i = rainDrops.length - 1; i >= 0; i--) {
    if (rainDrops[i].y >= h + 40) rainDrops.splice(i, 1);
  }
}

function heartPath(ctx, cx, cy, size) {
  const steps = 40;
  ctx.beginPath();
  for (let i = 0; i <= steps; i++) {
    const t = (i / steps) * Math.PI * 2;
    const x = 16 * Math.sin(t) ** 3;
    const y =
      13 * Math.cos(t) -
      5 * Math.cos(2 * t) -
      2 * Math.cos(3 * t) -
      Math.cos(4 * t);
    const sx = cx + (x * size) / 16;
    const sy = cy - (y * size) / 16;
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  }
  ctx.closePath();
}

const HEART_COLORS = [
  "rgb(255, 80, 120)", // BGR(120,80,255)
  "rgb(255, 105, 180)", // BGR(180,105,255)
  "rgb(255, 20, 147)", // BGR(147,20,255)
  "rgb(255, 130, 200)", // BGR(200,130,255)
];

function effectLove(ctx, w, h, t) {
  ctx.fillStyle = "rgba(255, 60, 120, 0.15)"; // BGR(120,60,255)
  ctx.fillRect(0, 0, w, h);

  for (let i = 0; i < 2; i++) {
    hearts.push({
      x: Math.random() * w,
      y: h + 30,
      size: randInt(18, 50),
      speed: 2.5 + Math.random() * 3.5,
      phase: Math.random() * 6.28,
      color: HEART_COLORS[(Math.random() * HEART_COLORS.length) | 0],
    });
  }

  ctx.save();
  ctx.globalAlpha = 0.8; // addWeighted(layer, 0.8, frame, 0.2)
  for (const ht of hearts) {
    ht.y -= ht.speed;
    const sway = Math.sin(t * 3 + ht.phase) * 20;
    heartPath(ctx, ht.x + sway, ht.y, ht.size);
    ctx.fillStyle = ht.color;
    ctx.fill();
  }
  ctx.restore();

  for (let i = hearts.length - 1; i >= 0; i--) {
    if (hearts[i].y <= -60) hearts.splice(i, 1);
  }
}

function effectDisco(ctx, w, h, t) {
  const hue = (t * 1.5) % 1;
  const beat = Math.sin(t * 22) > 0;

  // flash penuh
  ctx.fillStyle = `hsla(${hue * 360}, 100%, 50%, ${beat ? 0.45 : 0.2})`;
  ctx.fillRect(0, 0, w, h);

  // 6 beam segitiga, additive seperti addWeighted(frame, 1.0, beams, 0.35)
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  const n = 6;
  for (let i = 0; i < n; i++) {
    const x0 = Math.floor((w * (i + 0.5)) / n);
    const x1 = x0 + Math.floor(Math.sin(t * 4 + i) * w * 0.25);
    ctx.fillStyle = `hsla(${((hue + i / n) % 1) * 360}, 100%, 50%, 0.35)`;
    ctx.beginPath();
    ctx.moveTo(x0, 0);
    ctx.lineTo(x1 - 70, h);
    ctx.lineTo(x1 + 70, h);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();

  // confetti
  for (let i = 0; i < 25; i++) {
    ctx.beginPath();
    ctx.arc(Math.random() * w, Math.random() * h, randInt(2, 6), 0, Math.PI * 2);
    ctx.fillStyle = "#fff";
    ctx.fill();
  }

  // bola disko
  const ballSize = Math.max(24, Math.round(h * 0.042));
  const cy = ballSize + 10;
  ctx.beginPath();
  ctx.arc(w / 2, cy, ballSize, 0, Math.PI * 2);
  ctx.fillStyle = "#e6e6e6";
  ctx.fill();
  for (let i = 0; i < 8; i++) {
    const a = Math.random() * 6.28;
    const rr = Math.random() * (ballSize * 0.8);
    ctx.beginPath();
    ctx.arc(w / 2 + Math.cos(a) * rr, cy + Math.sin(a) * rr, 3, 0, Math.PI * 2);
    ctx.fillStyle = `hsl(${Math.random() * 360}, 100%, 55%)`;
    ctx.fill();
  }
}

function randInt(min, max) {
  return Math.floor(Math.random() * (max - min + 1)) + min;
}

// ---------------------------------------------------------------------------
// Render bantuan
// ---------------------------------------------------------------------------

function drawHand(ctx, lm, w, h) {
  const pts = lm.map((p) => ({ x: (1 - p.x) * w, y: p.y * h }));

  ctx.strokeStyle = "#00ff00";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.moveTo(pts[a].x, pts[a].y);
    ctx.lineTo(pts[b].x, pts[b].y);
  }
  ctx.stroke();

  ctx.fillStyle = "#ff0000";
  for (const p of pts) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawLabel(ctx, text, w, h) {
  const fontSize = Math.max(18, Math.round(h * 0.042));
  const x = 15;
  const y = h - 20;
  ctx.font = `600 ${fontSize}px system-ui, sans-serif`;
  ctx.textBaseline = "alphabetic";
  ctx.lineWidth = Math.max(4, Math.round(fontSize * 0.22));
  ctx.strokeStyle = "rgba(0,0,0,0.9)";
  ctx.strokeText(text, x, y);
  ctx.fillStyle = "#fff";
  ctx.fillText(text, x, y);
}

// ---------------------------------------------------------------------------
// Aplikasi
// ---------------------------------------------------------------------------

const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const startScreen = document.getElementById("startScreen");
const startBtn = document.getElementById("startBtn");
const startHint = document.getElementById("startHint");
const statusEl = document.getElementById("status");
const fpsEl = document.getElementById("fps");

let landmarker = null;
let modelPromise = null;
let running = false;
let rafId = 0;
let lastVideoTime = -1;
let lastT = 0;
let lastResult = { landmarks: [] };
let frameTimes = [];
const history = [];
const HISTORY_MAX = 6;

function setStatus(text) {
  statusEl.textContent = text;
}

async function ensureModel() {
  if (landmarker) return landmarker;
  if (modelPromise) return modelPromise;

  modelPromise = (async () => {
    setStatus("Memuat model…");
    const vision = await FilesetResolver.forVisionTasks(WASM_PATH);

    const options = (delegate) => ({
      baseOptions: { modelAssetPath: MODEL_PATH, delegate },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.6,
      minHandPresenceConfidence: 0.6,
      minTrackingConfidence: 0.6,
    });

    try {
      landmarker = await HandLandmarker.createFromOptions(vision, options("GPU"));
    } catch (err) {
      console.warn("GPU delegate gagal, fallback ke CPU:", err);
      landmarker = await HandLandmarker.createFromOptions(vision, options("CPU"));
    }

    setStatus("Model siap");
    return landmarker;
  })();

  return modelPromise;
}

async function startCamera() {
  startBtn.disabled = true;
  startHint.textContent = "";
  setStatus("Meminta izin kamera…");

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Browser ini tidak mendukung akses kamera (getUserMedia).");
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });

    video.srcObject = stream;
    await video.play();

    await new Promise((resolve) => {
      if (video.videoWidth > 0) return resolve();
      video.addEventListener("loadedmetadata", resolve, { once: true });
    });

    canvas.width = video.videoWidth || 1280;
    canvas.height = video.videoHeight || 720;

    await ensureModel();

    startScreen.classList.add("hidden");
    running = true;
    lastVideoTime = -1;
    frameTimes = [];
    setStatus("Kamera aktif");
    rafId = requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    startBtn.disabled = false;
    const msg =
      err?.name === "NotAllowedError"
        ? "Izin kamera ditolak. Kamu bisa mengizinkannya lewat ikon kamera di address bar."
        : err?.name === "NotFoundError"
          ? "Kamera tidak ditemukan."
          : err?.message || "Gagal membuka kamera.";
    startHint.textContent = msg;
    setStatus("Kamera tidak aktif");
  }
}

function loop(nowMs) {
  if (!running) return;

  // 1. Deteksi
  if (video.readyState >= 2) {
    const ts = Math.round(nowMs);
    if (ts > lastVideoTime) {
      lastVideoTime = ts;
      lastResult = landmarker.detectForVideo(video, ts) ?? { landmarks: [] };
    }
  }

  const hands = lastResult.landmarks ?? [];
  const w = canvas.width;
  const h = canvas.height;
  const t = nowMs / 1000;

  // 2. Stabilkan gestur via 6 frame terakhir (sama seperti Counter di Python)
  const gesture = detectGesture(hands, w, h);
  history.push(gesture);
  if (history.length > HISTORY_MAX) history.shift();

  let stable = null;
  if (history.length) {
    const counts = new Map();
    for (const g of history) counts.set(g, (counts.get(g) || 0) + 1);
    let common = null;
    let count = 0;
    for (const [g, c] of counts) {
      if (c > count) {
        common = g;
        count = c;
      }
    }
    if (common && count >= 4) stable = common;
  }

  // 3. Gambar
  ctx.clearRect(0, 0, w, h);

  if (stable === "rain") effectRain(ctx, w, h);
  else if (stable === "love") effectLove(ctx, w, h, t);
  else if (stable === "disco") effectDisco(ctx, w, h, t);
  else {
    rainDrops.length = 0;
    hearts.length = 0;
  }

  for (const lm of hands) drawHand(ctx, lm, w, h);
  drawLabel(ctx, stable ? LABELS[stable] : IDLE_LABEL, w, h);

  // 4. FPS
  frameTimes.push(nowMs);
  while (frameTimes.length > 30) frameTimes.shift();
  if (frameTimes.length > 1) {
    const span = frameTimes[frameTimes.length - 1] - frameTimes[0];
    const fps = ((frameTimes.length - 1) * 1000) / span;
    fpsEl.textContent = `${fps.toFixed(0)} fps`;
  }

  rafId = requestAnimationFrame(loop);
}

startBtn.addEventListener("click", startCamera);

// Preload model di latar belakang supaya klik "Mulai" terasa cepat.
ensureModel().catch((err) => {
  console.error(err);
  setStatus("Gagal memuat model");
});

// Hentikan loop kalau tab disembunyikan.
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    cancelAnimationFrame(rafId);
  } else if (running) {
    lastVideoTime = -1;
    rafId = requestAnimationFrame(loop);
  }
});
