# Kau Goreskan — TikTok Gesture Effects

Konversi web dari proyek Python [`izmaa23/Trend-tiktok`](https://github.com/izmaa23/Trend-tiktok)
(`gesture_effects.py`). Aplikasi mendeteksi gestur tangan lewat webcam dan
menampilkan efek real-time — **sepenuhnya di browser**, tanpa server dan tanpa
mengunggah video ke mana pun.

## Gestur

| Gestur | Efek |
| --- | --- |
| Jempol ke bawah | Hujan |
| Love / finger heart / two-hand heart | Hati beterbangan |
| Rock (`\m/`) | Disko |

## Cara kerja

- **MediaPipe Tasks Vision** (`@mediapipe/tasks-vision`, WASM + WebGL) untuk
  mendeteksi 21 landmark tangan per tangan, maksimal 2 tangan.
- Kamera dibuka lewat `getUserMedia`.
- Efek digambar di `<canvas>` 2D di atas `<video>`.
- Logika gestur (`handState`, `isRock`, `isThumbsDown`, `isFingerHeart`,
  `isTwoHandHeart`) di-port 1:1 dari Python.
- Stabilitas gestur memakai 6 frame terakhir (minimal 4 suara), sama seperti
  `Counter` + `deque` di versi Python.

## Menjalankan lokal

```bash
npm install
npm run dev
```

Buka URL yang ditampilkan Vite (biasanya `http://localhost:5173`). Kamera hanya
bisa diakses lewat `localhost` atau HTTPS.

## Build

```bash
npm run build     # hasil di dist/
npm run preview   # cek hasil build
```

## Deploy ke Cloudflare Pages

```bash
npm run deploy
```

atau hubungkan repo ke dashboard Cloudflare Pages dengan:

- Build command: `npm run build`
- Output directory: `dist`

Model (`hand_landmarker.task`, ~7.5 MB) dan file WASM di-host sendiri agar
same-origin dan aman terhadap header COOP/COEP di `_headers`.

### Deploy ke Cloudflare Workers (Static Assets)

Alternatif modern: buat `wrangler.jsonc` dengan `assets.directory: "./dist"`,
lalu `npx wrangler deploy`. File `_headers` juga didukung.

## Struktur

```
index.html
src/main.js          # seluruh logika + efek
src/style.css
public/models/       # hand_landmarker.task (di-commit)
public/_headers      # COOP/COEP, izin kamera, cache (ikut ter-copy ke dist)
scripts/copy-wasm.mjs# salin wasm dari node_modules -> public/wasm saat install
```

## Catatan

- Warna OpenCV adalah BGR; di Canvas sudah dikonversi ke RGB.
- `public/wasm/` dihasilkan otomatis oleh `postinstall`, tidak di-commit.
- Butuh browser modern (Chrome/Edge/Safari 16+). Inferensi memakai GPU bila
  tersedia, fallback ke CPU.
- Ini hanya mereplikasi preview lokal seperti `cv2.imshow`. Untuk live streaming
  ke TikTok dibutuhkan jalur RTMP/OBS, bukan aplikasi web ini.
