// Salin file WASM MediaPipe Tasks Vision dari node_modules ke public/wasm
// supaya di-host sendiri (same-origin), bukan hotlink ke CDN.
import { cpSync, existsSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const src = resolve(root, "node_modules/@mediapipe/tasks-vision/wasm");
const dest = resolve(root, "public/wasm");

if (!existsSync(src)) {
  console.warn("[copy-wasm] node_modules/@mediapipe/tasks-vision/wasm tidak ditemukan, lewati.");
  process.exit(0);
}

mkdirSync(dest, { recursive: true });
cpSync(src, dest, { recursive: true });
console.log("[copy-wasm] WASM disalin ke public/wasm");
