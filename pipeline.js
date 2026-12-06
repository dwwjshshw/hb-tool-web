// 浏览器内的识别管线：对着原版页面暴露 window.HB.recognize(file)，
// 返回值形状和桌面版 /ocr 的 JSON 一致，页面脚本因此一行都不用改。

import { Ocr, loadChars } from "./ocr.js";
import { extract } from "./extract.js";
import * as P from "./parse.js";
import { resizeLanczos } from "./imgproc.js";

const CAP = 1600;
let tiny = null, small = null, smallPending = null, tinyPending = null;

const drop = () => document.getElementById("drop");
const say = (html) => { const d = drop(); if (d) d.innerHTML = html; };
const ui = () => window.HBUI || null;
const bar = (frac, label) => ui()?.progress?.(frac, label);
const barDone = () => ui()?.done?.();

const mb = (n) => (n / 1048576).toFixed(1);

async function fetchBuf(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(url + " " + res.status);
  const total = Number(res.headers.get("content-length") || 0);
  if (!res.body || !total) {
    const buf = await res.arrayBuffer();
    onProgress?.(buf.byteLength, 0);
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
    onProgress?.(got, total);
  }
  const out = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out.buffer;
}

function session(url, onProgress) {
  return fetchBuf(url, onProgress).then((buf) =>
    ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }));
}

function bootOrt() {
  ort.env.wasm.wasmPaths = new URL("vendor/", document.baseURI).href;
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = "error";
}

function loadTiny() {
  if (tiny) return Promise.resolve(tiny);
  if (!tinyPending) {
    tinyPending = (async () => {
      bootOrt();
      bar(0, "正在下载识别模型（约 6MB）");
      // det 占 30%、rec 占 70%
      const got = [0, 0], tot = [1780590, 4462639];
      const tick = (i) => (g, t) => {
        got[i] = g;
        if (t) tot[i] = t;
        const frac = Math.min(1, (got[0] || 0) / tot[0] * 0.3 + (got[1] || 0) / tot[1] * 0.7);
        bar(frac, `正在下载识别模型 ${mb(got[0] + got[1])} / ${mb(tot[0] + tot[1])} MB`);
      };
      const keysP = fetch("models/keys_tiny.txt").then((r) => r.text());
      const det = await session("models/PP-OCRv6_tiny_det.onnx", tick(0));
      const rec = await session("models/PP-OCRv6_tiny_rec.onnx", tick(1));
      bar(1, "正在初始化识别引擎");
      const keys = await keysP;
      tiny = new Ocr(ort, det, rec, loadChars(keys));
      barDone();
      return tiny;
    })();
  }
  return tinyPending;
}

function loadSmall() {
  if (small) return Promise.resolve(small);
  if (!smallPending) {
    smallPending = (async () => {
      bootOrt();
      bar(0, "正在下载高精度模型（约 31MB，只需一次）");
      const got = [0, 0], tot = [9880512, 21159378];
      const tick = (i) => (g, t) => {
        got[i] = g;
        if (t) tot[i] = t;
        const frac = Math.min(1, (got[0] || 0) / tot[0] * 0.32 + (got[1] || 0) / tot[1] * 0.68);
        bar(frac, `正在下载高精度模型 ${mb(got[0] + got[1])} / ${mb(tot[0] + tot[1])} MB`);
      };
      const keysP = fetch("models/keys_small.txt").then((r) => r.text());
      const det = await session("models/PP-OCRv6_small_det.onnx", tick(0));
      const rec = await session("models/PP-OCRv6_small_rec.onnx", tick(1));
      bar(1, "正在初始化高精度引擎");
      const keys = await keysP;
      small = new Ocr(ort, det, rec, loadChars(keys));
      barDone();
      return small;
    })();
  }
  return smallPending;
}

async function toImageData(file) {
  const bmp = await createImageBitmap(file, { colorSpaceConversion: "none" });
  const cv = document.createElement("canvas");
  cv.width = bmp.width;
  cv.height = bmp.height;
  const ctx = cv.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const img = ctx.getImageData(0, 0, bmp.width, bmp.height);
  const full = { data: img.data, width: bmp.width, height: bmp.height };
  const k = Math.min(1, CAP / Math.max(full.width, full.height));
  return k >= 1 ? full : resizeLanczos(full, Math.round(full.width * k), Math.round(full.height * k));
}

const STAGE = { rot: "已转正", zoom: "放大重认", small: "高精度重认", up: "整图放大", scale80: "复核" };

async function recognize(file) {
  const t0 = performance.now();
  const img = await toImageData(file);
  const tinyEng = await loadTiny();
  let res = await extract(tinyEng, img);
  if (!(res.mac && res.sn) || P.conf(res.lines) < 0.95) {
    try {
      const smallEng = await loadSmall();
      const res2 = await extract(tinyEng, img, { small: smallEng });
      if ((res2.mac && res2.sn) || !(res.mac && res.sn)) res = res2;
    } catch (e) {
      console.warn("高精度模型没跑起来", e);
    }
  }
  say("<b>整页都能拖</b><br>或者点这里选择文件 / Ctrl+V 粘贴");
  barDone();
  const ok = Boolean(res.mac && res.sn);
  return {
    ok,
    mac: res.mac || "",
    sn: res.sn || "",
    raw: (res.lines || []).map((l) => l.text),
    size: [img.width, img.height],
    stage: res.stage,
    stageText: STAGE[res.stage] || "",
    rotated: Boolean(res.rotated),
    elapsed: (performance.now() - t0) / 1000,
    error: ok ? "" : "没能同时识别出 MAC 和 SN，可手动补齐",
  };
}

window.HB = { recognize, loadTiny, loadSmall };
loadTiny().catch((e) => { say("<b>模型加载失败</b><br>" + e.message); console.error(e); });
