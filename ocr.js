// PP-OCRv6 (PaddleX ONNX) 检测 + 识别的浏览器实现。
// 检测：DB 概率图 → 膨胀 → 连通域 → 主轴方向（PCA）→ 倾斜矩形；
// 识别：把倾斜矩形按主轴摆正裁出来，缩放到高 48、右侧补零到 320 再送进识别模型。

import { detTensor, recTensor, warpQuad } from "./imgproc.js";

const THRESH = 0.2;
const BOX_THRESH = 0.4;
const UNCLIP = 1.4;

function components(prob, H, W) {
  const mask = new Uint8Array(H * W);
  for (let i = 0; i < H * W; i++) mask[i] = prob[i] > THRESH ? 1 : 0;
  // 2x2 膨胀：把同一行里相邻的字粘成一条
  const dil = new Uint8Array(H * W);
  for (let y = 0; y < H; y++) {
    const r = y * W;
    for (let x = 0; x < W; x++) {
      if (!mask[r + x]) continue;
      dil[r + x] = 1;
      if (x + 1 < W) dil[r + x + 1] = 1;
      if (y + 1 < H) {
        dil[r + W + x] = 1;
        if (x + 1 < W) dil[r + W + x + 1] = 1;
      }
    }
  }
  const seen = new Uint8Array(H * W);
  const stack = new Int32Array(H * W);
  const out = [];
  for (let start = 0; start < H * W; start++) {
    if (!dil[start] || seen[start]) continue;
    let sp = 0;
    stack[sp++] = start;
    seen[start] = 1;
    const px = [];
    let sx = 0, sy = 0, psum = 0;
    while (sp) {
      const idx = stack[--sp];
      const y = (idx / W) | 0, x = idx - y * W;
      px.push(idx);
      sx += x; sy += y; psum += prob[idx];
      if (x > 0) { const n = idx - 1; if (dil[n] && !seen[n]) { seen[n] = 1; stack[sp++] = n; } }
      if (x + 1 < W) { const n = idx + 1; if (dil[n] && !seen[n]) { seen[n] = 1; stack[sp++] = n; } }
      if (y > 0) { const n = idx - W; if (dil[n] && !seen[n]) { seen[n] = 1; stack[sp++] = n; } }
      if (y + 1 < H) { const n = idx + W; if (dil[n] && !seen[n]) { seen[n] = 1; stack[sp++] = n; } }
    }
    const n = px.length;
    const score = psum / n;
    if (score < BOX_THRESH || n < 12) continue;
    const cx = sx / n, cy = sy / n;
    let sxx = 0, syy = 0, sxy = 0;
    for (const idx of px) {
      const y = (idx / W) | 0, x = idx - y * W;
      const dx = x - cx, dy = y - cy;
      sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
    }
    let ang = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    if (ang > Math.PI / 2) ang -= Math.PI;
    if (ang < -Math.PI / 2) ang += Math.PI;
    const cos = Math.cos(ang), sin = Math.sin(ang);
    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    for (const idx of px) {
      const y = (idx / W) | 0, x = idx - y * W;
      const dx = x - cx, dy = y - cy;
      const u = dx * cos + dy * sin, v = -dx * sin + dy * cos;
      if (u < minU) minU = u;
      if (u > maxU) maxU = u;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const len = maxU - minU + 1, hgt = maxV - minV + 1;
    if (len < 4 || hgt < 4) continue;
    const d = Math.max(1, (len * hgt * UNCLIP) / (2 * (len + hgt)));
    const mu = (minU + maxU) / 2, mv = (minV + maxV) / 2;
    out.push({
      cx: cx + mu * cos - mv * sin,
      cy: cy + mu * sin + mv * cos,
      ang, len: len + 2 * d, hgt: hgt + 2 * d, score,
    });
  }
  return out;
}

export class Ocr {
  constructor(ort, det, rec, chars) {
    this.ort = ort;
    this.det = det;
    this.rec = rec;
    this.chars = chars;
  }

  async detect(img, maxSide = 736) {
    const t = detTensor(img, maxSide);
    const out = await this.det.run({ x: new this.ort.Tensor("float32", t.data, t.dims) });
    const o = out[Object.keys(out)[0]];
    const H = o.dims[2], W = o.dims[3];
    const sx = img.width / W, sy = img.height / H;
    return components(o.data, H, W)
      .map((q) => ({ ...q, cx: q.cx * sx, cy: q.cy * sy, len: q.len * sx, hgt: q.hgt * sy }))
      .sort((a, b) => a.cy - b.cy || a.cx - b.cx);
  }

  async recognize(img, q) {
    const c = warpQuad(img, q.cx, q.cy, q.ang, q.len, q.hgt);
    if (!c || c.width < 4 || c.height < 4) return { text: "", score: 0 };
    const t = recTensor(c);
    const out = await this.rec.run({ x: new this.ort.Tensor("float32", t.data, t.dims) });
    const o = out[Object.keys(out)[0]];
    const T = o.dims[1], C = o.dims[2];
    const d = o.data;
    let prev = -1, text = "", sum = 0, cnt = 0;
    for (let t2 = 0; t2 < T; t2++) {
      const base = t2 * C;
      let best = 0, bestP = d[base];
      for (let c2 = 1; c2 < C; c2++) {
        const p = d[base + c2];
        if (p > bestP) { bestP = p; best = c2; }
      }
      if (best !== prev && best !== 0) {
        text += this.chars[best] ?? "";
        sum += bestP;
        cnt++;
      }
      prev = best;
    }
    return { text, score: cnt ? sum / cnt : 0 };
  }

  async lines(img, maxSide = 736) {
    const quads = await this.detect(img, maxSide);
    const out = [];
    for (const q of quads) {
      const r = await this.recognize(img, q);
      const text = r.text.trim();
      if (!text) continue;
      const half = q.len / 2;
      out.push({
        y: q.cy,
        x0: q.cx - half,
        x1: q.cx + half,
        text,
        score: r.score,
        ang: q.ang,
      });
    }
    out.sort((a, b) => a.y - b.y || a.x0 - b.x0);
    return out;
  }
}

export function loadChars(text) {
  const keys = text.replace(/\r/g, "").split("\n");
  if (keys.length && keys[keys.length - 1] === "") keys.pop();
  return ["blank", ...keys, " "];
}
