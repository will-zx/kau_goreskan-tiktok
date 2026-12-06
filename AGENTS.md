# Panduan Proyek

## Ringkasan

`kau-goreskan-tiktok` adalah aplikasi Vite vanilla JavaScript untuk efek
gestur tangan real-time menggunakan MediaPipe Tasks Vision.

## Struktur Penting

- `src/main.js` — inisialisasi kamera, deteksi gestur, loop render, dan efek.
- `src/style.css` — layout desktop/mobile dan halaman persiapan kamera.
- `public/effects/cloud.png` — aset awan yang dipakai efek hujan.
- `public/models/` — model Hand Landmarker.
- `public/wasm/` — runtime MediaPipe WASM.

## Perintah

```bash
npm run dev
npm run build
npm run preview -- --host 0.0.0.0 --port 4173
```

Sebelum commit, jalankan:

```bash
node --check src/main.js
npm run build
git diff --check
```

## Panduan Implementasi

- Gunakan delta waktu berbasis detik untuk semua animasi agar kecepatannya sama
  di desktop dan mobile.
- Jangan mengembalikan animasi berbasis jumlah frame atau menghapus clamp delta
  waktu tanpa pengujian mobile.
- Efek hujan harus memakai `public/effects/cloud.png`, bukan menggambar ulang
  awan secara procedural.
- Drop hujan baru di-spawn setelah drop lama di-update agar tidak ada jarak
  awal yang terlihat dari dasar awan.
- Pertahankan perilaku stop/restart kamera dan fallback delegate GPU ke CPU.
- Perubahan responsive harus diuji pada mobile portrait, mobile landscape, dan
  desktop.

## Validasi Visual

Periksa halaman awal sebelum kamera aktif, tampilan kamera aktif, serta efek
rain, love, dan disco. Pastikan tidak ada overflow horizontal dan footer tetap
terbaca pada layar kecil.
