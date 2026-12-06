import { Ocr, loadChars } from "./ocr.js";
import { extract } from "./extract.js";
import { resizeLanczos } from "./imgproc.js";
import * as P from "./parse.js";

const CAP = 1600;           // 长边超过就等比缩小（和桌面版一致）
const state = { tiny: null, small: null, smallLoading: null, order: "old", last: null };

const $ = (id) => document.getElementById(id);
const bar = $("bar"), barFill = bar.querySelector("i");
const statusEl = $("status");

function setStatus(t) { statusEl.textContent = t || ""; }
function progress(p) {
  bar.classList.toggle("show", p != null);
  barFill.style.width = p == null ? "0" : `${Math.round(p * 100)}%`;
}

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} ${res.status}`);
  const total = Number(res.headers.get("content-length") || 0);
  if (!res.body || !total) {
    const buf = await res.arrayBuffer();
    onProgress?.(1);
    return buf;
  }
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress?.(got / total);
  }
  const out = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out.buffer;
}

async function makeSession(url, onProgress) {
  const buf = await fetchWithProgress(url, onProgress);
  return ort.InferenceSession.create(buf, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
}

async function loadTiny() {
  if (state.tiny) return state.tiny;
  ort.env.wasm.wasmPaths = new URL("vendor/", document.baseURI).href;
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = "error";
  setStatus("正在加载识别模型（约 6MB）…");
  progress(0);
  const [detP, recP, keys] = await Promise.all([
    makeSession("models/PP-OCRv6_tiny_det.onnx", (p) => progress(p * 0.35)),
    makeSession("models/PP-OCRv6_tiny_rec.onnx", (p) => progress(0.35 + p * 0.6)),
    fetch("models/keys_tiny.txt").then((r) => r.text()),
  ]);
  progress(null);
  setStatus("");
  state.tiny = new Ocr(ort, detP, recP, loadChars(keys));
  return state.tiny;
}

function loadSmall() {
  if (state.small) return Promise.resolve(state.small);
  if (!state.smallLoading) {
    state.smallLoading = (async () => {
      setStatus("正在加载高精度模型（约 31MB，只需一次）…");
      progress(0);
      const [detP, recP, keys] = await Promise.all([
        makeSession("models/PP-OCRv6_small_det.onnx", (p) => progress(p * 0.3)),
        makeSession("models/PP-OCRv6_small_rec.onnx", (p) => progress(0.3 + p * 0.68)),
        fetch("models/keys_small.txt").then((r) => r.text()),
      ]);
      progress(null);
      setStatus("");
      state.small = new Ocr(ort, detP, recP, loadChars(keys));
      return state.small;
    })();
  }
  return state.smallLoading;
}

async function toImageData(blob) {
  // 先按原始分辨率解出来，再用 Lanczos 压到 1600（和桌面版 PIL 的 LANCZOS 对齐）
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: "none" });
  const cv = document.createElement("canvas");
  cv.width = bmp.width; cv.height = bmp.height;
  const ctx = cv.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const img = ctx.getImageData(0, 0, bmp.width, bmp.height);
  const full = { data: img.data, width: bmp.width, height: bmp.height };
  const k = Math.min(1, CAP / Math.max(full.width, full.height));
  if (k >= 1) return full;
  return resizeLanczos(full, Math.round(full.width * k), Math.round(full.height * k));
}

function show(res, imgSize, ms) {
  const card = $("card");
  card.classList.add("show");
  state.last = res;
  const ok = res.mac && res.sn;
  $("mac").value = res.mac || "";
  $("sn").value = res.sn || "";
  renderCode();
  const bits = [];
  if (imgSize) bits.push(`${imgSize[0]}×${imgSize[1]}`);
  if (res.stage && res.stage !== "base") bits.push({ zoom: "放大重认", small: "高精度重认", up: "整图放大" }[res.stage] || res.stage);
  if (res.rotated) bits.push(`已旋正 ${res.rotated}°`);
  if (ms) bits.push(`${(ms / 1000).toFixed(2)}s`);
  const meta = $("meta");
  meta.className = ok ? "meta" : "meta bad";
  meta.textContent = ok ? bits.join("　·　") : `没认全，手动把缺的补上　·　${bits.join("　·　")}`;
  const raw = (res.lines || []).map((l) => l.text).join("\n");
  $("raw").textContent = raw;
}

async function renderCode() {
  const macIn = $("mac").value.toUpperCase().replace(/[^0-9A-F]/g, "");
  const snIn = $("sn").value.toUpperCase().replace(/\s+/g, "");
  const codeEl = $("code");
  if (macIn.length < 12 || snIn.length < 6) {
    codeEl.textContent = "— — — — — — — — — —";
    codeEl.classList.add("bad");
    return;
  }
  codeEl.classList.remove("bad");
  codeEl.textContent = await P.code(macIn.slice(0, 12), snIn, state.order);
}

async function handle(blob) {
  const t0 = performance.now();
  try {
    const img = await toImageData(blob);
    const tiny = await loadTiny();
    let res = await extract(tiny, img);
    const weak = !(res.mac && res.sn) || P.conf(res.lines) < 0.9;
    if (weak) {
      try {
        const small = await loadSmall();
        res = await extract(tiny, img, { small });
      } catch (e) {
        console.warn("small 模型不可用", e);
      }
    }
    show(res, [img.width, img.height], performance.now() - t0);
  } catch (e) {
    console.error(e);
    const card = $("card");
    card.classList.add("show");
    $("code").textContent = "识别失败";
    $("code").classList.add("bad");
    $("meta").className = "meta bad";
    $("meta").textContent = String(e.message || e);
  }
}

// —— 交互 ——
const drop = $("drop"), file = $("file");
drop.addEventListener("click", () => file.click());
file.addEventListener("change", () => { if (file.files[0]) handle(file.files[0]); file.value = ""; });
["dragenter", "dragover"].forEach((t) =>
  drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("hot"); }));
["dragleave", "drop"].forEach((t) =>
  drop.addEventListener(t, () => drop.classList.remove("hot")));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  const f = e.dataTransfer?.files?.[0];
  if (f) handle(f);
});
window.addEventListener("paste", (e) => {
  for (const item of e.clipboardData?.items || []) {
    if (item.type.startsWith("image/")) {
      const f = item.getAsFile();
      if (f) handle(f);
      break;
    }
  }
});
$("seg").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  state.order = b.dataset.order;
  [...$("seg").children].forEach((x) => x.classList.toggle("on", x === b));
  renderCode();
});
["mac", "sn"].forEach((id) => $(id).addEventListener("input", renderCode));
$("copy").addEventListener("click", async () => {
  const text = $("code").textContent;
  if (!/^\d{10}$/.test(text)) return;
  try {
    await navigator.clipboard.writeText(text);
    $("copy").textContent = "已复制";
    setTimeout(() => ($("copy").textContent = "复制解锁码"), 1200);
  } catch {
    $("copy").textContent = "复制失败";
  }
});

loadTiny().catch((e) => { setStatus(`模型加载失败：${e.message}`); console.error(e); });
