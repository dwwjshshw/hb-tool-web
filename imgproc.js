// RGBA 图像基础操作：缩放 / 裁剪 / 旋转，全部按 cv2.INTER_LINEAR 的半像素中心做双线性。

export function resize(img, dw, dh) {
  const { data: s, width: sw, height: sh } = img;
  const out = new Uint8ClampedArray(dw * dh * 4);
  const sx = sw / dw, sy = sh / dh;
  for (let y = 0; y < dh; y++) {
    let fy = (y + 0.5) * sy - 0.5;
    if (fy < 0) fy = 0;
    let y0 = Math.floor(fy), y1 = y0 + 1;
    const wy = fy - y0;
    if (y1 >= sh) { y1 = sh - 1; }
    if (y0 >= sh) { y0 = sh - 1; }
    const r0 = y0 * sw * 4, r1 = y1 * sw * 4, ro = y * dw * 4;
    for (let x = 0; x < dw; x++) {
      let fx = (x + 0.5) * sx - 0.5;
      if (fx < 0) fx = 0;
      let x0 = Math.floor(fx), x1 = x0 + 1;
      const wx = fx - x0;
      if (x1 >= sw) { x1 = sw - 1; }
      if (x0 >= sw) { x0 = sw - 1; }
      const a = r0 + x0 * 4, b = r0 + x1 * 4, c = r1 + x0 * 4, d = r1 + x1 * 4, o = ro + x * 4;
      for (let k = 0; k < 4; k++) {
        const top = s[a + k] + (s[b + k] - s[a + k]) * wx;
        const bot = s[c + k] + (s[d + k] - s[c + k]) * wx;
        out[o + k] = top + (bot - top) * wy;
      }
    }
  }
  return { data: out, width: dw, height: dh };
}

export function crop(img, x0, y0, x1, y1) {
  const { data: s, width: sw } = img;
  x0 = Math.max(0, Math.round(x0)); y0 = Math.max(0, Math.round(y0));
  x1 = Math.min(img.width, Math.round(x1)); y1 = Math.min(img.height, Math.round(y1));
  const w = Math.max(1, x1 - x0), h = Math.max(1, y1 - y0);
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    const so = ((y0 + y) * sw + x0) * 4;
    out.set(s.subarray(so, so + w * 4), y * w * 4);
  }
  return { data: out, width: w, height: h };
}

export function rotate(img, deg) {
  const { data: s, width: sw, height: sh } = img;
  if (deg === 180) {
    const out = new Uint8ClampedArray(sw * sh * 4);
    for (let y = 0; y < sh; y++) {
      for (let x = 0; x < sw; x++) {
        const a = (y * sw + x) * 4, b = ((sh - 1 - y) * sw + (sw - 1 - x)) * 4;
        out[b] = s[a]; out[b + 1] = s[a + 1]; out[b + 2] = s[a + 2]; out[b + 3] = s[a + 3];
      }
    }
    return { data: out, width: sw, height: sh };
  }
  const w = sh, h = sw;
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      const a = (y * sw + x) * 4;
      const ny = deg === 90 ? x : w - 1 - x;
      const nx = deg === 90 ? sh - 1 - y : y;
      const b = (ny * w + nx) * 4;
      out[b] = s[a]; out[b + 1] = s[a + 1]; out[b + 2] = s[a + 2]; out[b + 3] = s[a + 3];
    }
  }
  return { data: out, width: w, height: h };
}

// 检测输入：长边 ≤ maxSide，且宽高取整到 32 的倍数（和 PaddleOCR 的 DetPreProcess 一致）
export function detTensor(img, maxSide = 736, mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]) {
  const h0 = img.height, w0 = img.width;
  let ratio = 1;
  if (Math.max(h0, w0) > maxSide) ratio = maxSide / Math.max(h0, w0);
  const rh = Math.max(32, Math.round((h0 * ratio) / 32) * 32);
  const rw = Math.max(32, Math.round((w0 * ratio) / 32) * 32);
  const r = resize(img, rw, rh);
  const n = rh * rw;
  const out = new Float32Array(3 * n);
  const d = r.data;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    out[i] = (d[p + 2] / 255 - mean[0]) / std[0];
    out[n + i] = (d[p + 1] / 255 - mean[1]) / std[1];
    out[2 * n + i] = (d[p] / 255 - mean[2]) / std[2];
  }
  return { data: out, dims: [1, 3, rh, rw], scale: { h: rh / h0, w: rw / w0 } };
}

// 识别输入：高度 48，宽度按比例（上限 maxW），归一化 (x/255-0.5)/0.5
// 和 rapidocr 的 resize_norm_img 对齐：高度 48，宽度按比例，右侧补零到 320
export function recTensor(cropImg, imgW = 320) {
  const h = 48;
  const ratio = cropImg.width / cropImg.height;
  const maxRatio = Math.max(imgW / h, ratio);
  const padW = Math.max(imgW, Math.floor(h * maxRatio));
  const w = Math.min(Math.ceil(h * ratio), padW);
  const r = resize(cropImg, Math.max(8, w), h);
  const n = h * padW;
  const out = new Float32Array(3 * n);
  const d = r.data;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * padW + x, p = (y * w + x) * 4;
      out[i] = (d[p + 2] / 255 - 0.5) / 0.5;
      out[n + i] = (d[p + 1] / 255 - 0.5) / 0.5;
      out[2 * n + i] = (d[p] / 255 - 0.5) / 0.5;
    }
  }
  return { data: out, dims: [1, 3, h, padW] };
}

// 按主轴摆正裁一块倾斜矩形（相当于 rapidocr 的 get_rotate_crop_image）
export function warpQuad(img, cx, cy, ang, len, hgt) {
  const w = Math.max(4, Math.round(len)), h = Math.max(4, Math.round(hgt));
  if (!isFinite(w) || !isFinite(h)) return null;
  const { data: s, width: sw, height: sh } = img;
  const cos = Math.cos(ang), sin = Math.sin(ang);
  const out = new Uint8ClampedArray(w * h * 4);
  const maxX = sw - 1, maxY = sh - 1;
  for (let v = 0; v < h; v++) {
    const dv = v - h / 2 + 0.5;
    for (let u = 0; u < w; u++) {
      const du = u - w / 2 + 0.5;
      let fx = cx + du * cos - dv * sin;
      let fy = cy + du * sin + dv * cos;
      fx = fx < 0 ? 0 : fx > maxX ? maxX : fx;
      fy = fy < 0 ? 0 : fy > maxY ? maxY : fy;
      const x0 = fx | 0, y0 = fy | 0;
      const x1 = x0 < maxX ? x0 + 1 : x0, y1 = y0 < maxY ? y0 + 1 : y0;
      const wx = fx - x0, wy = fy - y0;
      const a = (y0 * sw + x0) * 4, b = (y0 * sw + x1) * 4;
      const c = (y1 * sw + x0) * 4, d = (y1 * sw + x1) * 4;
      const o = (v * w + u) * 4;
      for (let k = 0; k < 4; k++) {
        const top = s[a + k] + (s[b + k] - s[a + k]) * wx;
        const bot = s[c + k] + (s[d + k] - s[a + k]) * wx;
        out[o + k] = top + ((s[c + k] + (s[d + k] - s[c + k]) * wx) - top) * wy;
      }
    }
  }
  return { data: out, width: w, height: h };
}

// Lanczos3 降采样（只用于把超大原图压到 1600，和桌面端 PIL 的 LANCZOS 对齐）
function lanczosW(x) {
  if (x === 0) return 1;
  if (x < -3 || x > 3) return 0;
  const px = Math.PI * x;
  return (3 * Math.sin(px) * Math.sin(px / 3)) / (px * px);
}

function taps(n, dn, a = 3) {
  const scale = n / dn;
  const support = a * Math.max(1, scale);
  const out = [];
  for (let i = 0; i < dn; i++) {
    const center = (i + 0.5) * scale - 0.5;
    let lo = Math.floor(center - support), hi = Math.ceil(center + support);
    if (lo < 0) lo = 0;
    if (hi > n - 1) hi = n - 1;
    const idx = [], w = [];
    let sum = 0;
    for (let j = lo; j <= hi; j++) {
      const wt = lanczosW((j - center) / Math.max(1, scale));
      if (wt === 0) continue;
      idx.push(j); w.push(wt); sum += wt;
    }
    if (!sum) { idx.length = 0; idx.push(Math.min(n - 1, Math.round(center))); w.length = 0; w.push(1); sum = 1; }
    for (let k = 0; k < w.length; k++) w[k] /= sum;
    out.push([idx, w]);
  }
  return out;
}

export function resizeLanczos(img, dw, dh) {
  const { data, width: sw, height: sh } = img;
  const wx = taps(sw, dw);
  const mid = new Float32Array(dw * sh * 3);
  for (let y = 0; y < sh; y++) {
    const row = y * sw * 4;
    for (let x = 0; x < dw; x++) {
      const [idx, w] = wx[x];
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < idx.length; k++) {
        const p = row + idx[k] * 4;
        r += data[p] * w[k]; g += data[p + 1] * w[k]; b += data[p + 2] * w[k];
      }
      const o = (y * dw + x) * 3;
      mid[o] = r; mid[o + 1] = g; mid[o + 2] = b;
    }
  }
  const wy = taps(sh, dh);
  const out = new Uint8ClampedArray(dw * dh * 4);
  for (let y = 0; y < dh; y++) {
    const [idx, w] = wy[y];
    for (let x = 0; x < dw; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < idx.length; k++) {
        const p = (idx[k] * dw + x) * 3;
        r += mid[p] * w[k]; g += mid[p + 1] * w[k]; b += mid[p + 2] * w[k];
      }
      const o = (y * dw + x) * 4;
      out[o] = r; out[o + 1] = g; out[o + 2] = b; out[o + 3] = 255;
    }
  }
  return { data: out, width: dw, height: dh };
}
