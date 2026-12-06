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

async function fetchBuf(url, onProgress, retry = 1) {
  let res;
  try {
    res = await fetch(url);
  } catch (e) {
    if (retry > 0) return fetchBuf(url, onProgress, retry - 1);
    throw e;
  }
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
    const next = reader.read();
    const guard = new Promise((_, rej) => setTimeout(() => rej(new Error("下载超时")), 20000));
    const { done, value } = await Promise.race([next, guard]);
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

const OPT = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };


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
      const NOM = 6243229; // 两个模型的真实字节数（content-length 是 gzip 后的，不能用来算进度）
      const got = [0, 0];
      const tick = (i) => (g) => {
        got[i] = g;
        const sum = got[0] + got[1];
        bar(Math.min(1, sum / NOM), `正在下载识别模型 ${mb(sum)} / ${mb(NOM)} MB`);
      };
      const keysP = fetch("models/keys_tiny.txt").then((r) => r.text());
      const bufs = await Promise.all([
        fetchBuf("models/PP-OCRv6_tiny_det.onnx", tick(0)),
        fetchBuf("models/PP-OCRv6_tiny_rec.onnx", tick(1)),
      ]);
      bar(1, "正在初始化识别引擎…");
      const det = await ort.InferenceSession.create(bufs[0], OPT);
      const rec = await ort.InferenceSession.create(bufs[1], OPT);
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
      const NOM = 31039890;
      const got = [0, 0];
      const tick = (i) => (g) => {
        got[i] = g;
        const sum = got[0] + got[1];
        bar(Math.min(1, sum / NOM), `正在下载高精度模型 ${mb(sum)} / ${mb(NOM)} MB（只需一次）`);
      };
      const keysP = fetch("models/keys_small.txt").then((r) => r.text());
      const bufs = await Promise.all([
        fetchBuf("models/PP-OCRv6_small_det.onnx", tick(0)),
        fetchBuf("models/PP-OCRv6_small_rec.onnx", tick(1)),
      ]);
      bar(1, "正在初始化高精度引擎（首次约 10 秒）…");
      const det = await ort.InferenceSession.create(bufs[0], OPT);
      const rec = await ort.InferenceSession.create(bufs[1], OPT);
      const keys = await keysP;
      small = new Ocr(ort, det, rec, loadChars(keys));
      barDone();
      return small;
    })();
  }
  return smallPending;
}

async function readBytes(file, tries = 3) {
  for (let i = 0; i < tries; i++) {
    try {
      const buf = await file.arrayBuffer();
      if (buf && buf.byteLength > 0) return buf;
    } catch (e) {
      console.warn(`读文件失败（第 ${i + 1} 次）`, e.name || e);
    }
    await new Promise((r) => setTimeout(r, 150 * (i + 1)));
  }
  return null;
}

async function materialize(file) {
  // 微信拖拽给的是「延迟交付 / 沙盒容器」里的文件，直接解码会 NotReadableError，先把字节读出来
  const buf = await readBytes(file);
  if (buf) return buf.byteLength === file.size ? file : new Blob([buf], { type: file.type || "image/jpeg" });
  return file;
}

async function decodeBitmap(blob) {
  for (const opts of [{ colorSpaceConversion: "none" }, undefined]) {
    try {
      return await createImageBitmap(blob, opts);
    } catch (e) {
      console.warn("createImageBitmap 失败", opts, e);
    }
  }
  // 最后一条路：交给 <img> 解码
  const url = URL.createObjectURL(blob);
  try {
    const im = new Image();
    im.src = url;
    await im.decode();
    return im;
  } finally {
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }
}

async function toImageData(file) {
  const data = await materialize(file);
  const bmp = await decodeBitmap(data);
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
  let img;
  try {
    img = await toImageData(file);
  } catch (e) {
    const err = new Error("浏览器读不到这个文件（微信沙盒里的临时文件常这样）。已帮你打开文件选择器，或者直接 Ctrl+V 粘贴。");
    err.openPicker = true;
    throw err;
  }
  // 微信拖拽有时给的是空白占位图，先看一眼整图是不是几乎没有内容
  {
    const d = img.data;
    let sum = 0, sum2 = 0, n = 0;
    for (let i = 0; i < d.length; i += 4 * 37) {
      const v = (d[i] + d[i + 1] + d[i + 2]) / 3;
      sum += v; sum2 += v * v; n++;
    }
    const mean = sum / Math.max(1, n);
    const sd = Math.sqrt(Math.max(0, sum2 / Math.max(1, n) - mean * mean));
    if (sd < 3) throw new Error("这张图几乎是纯色（微信拖拽有时只给空白占位图）。请按 Ctrl+V 粘贴，或点框里选择文件。");
  }
  const tinyEng = await loadTiny();
  let res = await extract(tinyEng, img);
  if (!(res.mac && res.sn) || P.conf(res.lines) < 0.95) {
    // 已经有能用的结果时最多等 8 秒；一个字都没认全就老实等高精度模型（否则用户什么也拿不到）
    const wait = res.mac && res.sn ? SMALL_WAIT : 90000;
    const smallEng = await ensureSmall(wait);
    if (smallEng) {
      try {
        const res2 = await extract(tinyEng, img, { small: smallEng });
        if ((res2.mac && res2.sn) || !(res.mac && res.sn)) res = res2;
      } catch (e) {
        console.warn("高精度模型没跑起来", e);
      }
    } else {
      loadSmall().catch(() => {}); // 后台接着下，下一张就能用上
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

const SMALL_WAIT = 8000;

async function ensureSmall(maxWait) {
  if (small) return small;
  const p = loadSmall().catch(() => null);
  if (!maxWait) return null;
  return Promise.race([p, new Promise((r) => setTimeout(() => r(null), maxWait))]);
}

window.HB = { recognize, loadTiny, loadSmall, ensureSmall };
loadTiny().catch((e) => { say("<b>模型加载失败</b><br>" + e.message); console.error(e); });
