// 识别级联 + 投票：tiny 先认 → 不够就转正/放大 → 必要时上 small 高精度；
// 每个字段由各轮读数投票决定（≥2 票胜出，平票看信心），比只跑一条链更稳。
import { rotate, crop, resize } from "./imgproc.js";
import * as P from "./parse.js";

const better = (a, b) => P.cmpRank(P.rank(a), P.rank(b)) > 0;

export function zoomBox(lines) {
  if (!lines.length) return null;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const l of lines) {
    x0 = Math.min(x0, l.x0 ?? 0);
    x1 = Math.max(x1, l.x1 ?? 0);
    y0 = Math.min(y0, l.y);
    y1 = Math.max(y1, l.y);
  }
  const h = Math.max(24, (y1 - y0) / Math.max(1, lines.length - 1));
  const padX = Math.max(12, (x1 - x0) * 0.05), padY = h * 1.2;
  return { x0: x0 - padX, y0: y0 - padY, x1: x1 + padX, y1: y1 + padY };
}

function fieldScore(lines, mac, sn) {
  let s = 1;
  for (const l of lines) {
    const flat = l.text.replace(/[^0-9A-Za-z]/g, "").toUpperCase();
    if (mac && flat.includes(mac.slice(0, 4))) s = Math.min(s, l.score);
    else if (sn && flat.includes(sn.slice(0, 5))) s = Math.min(s, l.score);
  }
  return s;
}

function flatText(t) { return t.replace(/[^0-9A-Za-z/]/g, "").toUpperCase(); }

// 这个字段是不是「一行就读全了」——比拼接+补尾巴猜出来的可信
function cleanIn(lines, value, kinds) {
  if (!value) return false;
  const v = value.replace(/\//g, "");
  for (const l of lines) {
    const t = flatText(l.text).replace(/\//g, "");
    if (t.includes(v)) return true;
  }
  return false;
}

function structScore(lines, mac) {
  // 地址碎片的冒号分组越规整（都是 2 位十六进制一组），越可信
  let best = 0;
  for (const l of lines) {
    const flat = l.text.replace(/[^0-9A-Za-z]/g, "").toUpperCase();
    if (!mac || !flat.includes(mac.slice(0, 4))) continue;
    const t = l.text.trim();
    if (!t.includes(":") && !t.includes("：")) continue;
    const groups = t.replace(/^[:：]+|[:：]+$/g, "").split(/[:：]/);
    const good = groups.filter((g) => g.length === 2).length / groups.length;
    if (good > best) best = good;
  }
  return best;
}

async function linesOf(ocr, img) {
  const raw = await ocr.lines(img);
  const lines = P.flipped(raw) ? raw.slice().reverse() : raw;
  return { raw, lines };
}

async function zoomRead(ocr, img, lines, target) {
  const b = zoomBox(lines);
  if (!b) return null;
  const c = crop(img, b.x0, b.y0, b.x1, b.y1);
  const k = Math.min(4, Math.max(1, target / Math.max(c.width, c.height)));
  const up = k > 1.01 ? resize(c, Math.round(c.width * k), Math.round(c.height * k)) : c;
  const z = await linesOf(ocr, up);
  const [mac, sn] = P.ext(z.lines);
  return { mac, sn, lines: z.lines };
}

function voteField(cands, key) {
  const tally = new Map();
  for (const c of cands) {
    const v = c[key];
    if (!v) continue;
    const clean = cleanIn(c.lines, v) ? 1 : 0;
    const prev = tally.get(v);
    if (prev) {
      prev.n += 1;
      prev.clean += clean;
    } else {
      tally.set(v, { n: 1, clean, conf: P.conf(c.lines), struct: structScore(c.lines, v) });
    }
  }
  let best = null;
  for (const [v, info] of tally) {
    const st = key === "mac" ? info.struct : 0;
    // 优先：一行读全的票数 > 总票数 > 冒号规整度 > 信心
    const score = [info.clean, info.n, st, info.conf];
    if (!best || score[0] > best.score[0]
      || (score[0] === best.score[0] && score[1] > best.score[1])
      || (score[0] === best.score[0] && score[1] === best.score[1] && score[2] > best.score[2])
      || (score[0] === best.score[0] && score[1] === best.score[1] && score[2] === best.score[2] && score[3] > best.score[3])) {
      best = { v, score };
    }
  }
  return best ? best.v : null;
}

export async function extract(ocr, img, opts = {}) {
  const small = opts.small || null;
  const zoomTarget = opts.zoomTarget ?? 1400;
  const cands = [];
  const add = (r, tag) => {
    if (!r || (!r.mac && !r.sn)) return;
    cands.push({ ...r, tag });
  };

  let { lines } = await linesOf(ocr, img);
  let [mac, sn] = P.ext(lines);
  let rotated = 0;
  let stage = "base";
  add({ mac, sn, lines }, "base");

  if (!(mac && sn)) {
    const trials = [];
    for (const deg of [180, 90, 270]) trials.push({ deg, ...(await linesOf(ocr, rotate(img, deg))) });
    let best = null;
    for (const t of trials) if (!best || better(t.lines, best.lines)) best = t;
    if (best && better(best.lines, lines)) {
      lines = best.lines;
      rotated = best.deg;
      [mac, sn] = P.ext(lines);
      stage = "rot";
      add({ mac, sn, lines }, stage);
    }
  }

  if (!(mac && sn)) {
    const z = await zoomRead(ocr, img, lines, zoomTarget);
    if (z) {
      mac = mac || z.mac;
      sn = sn || z.sn;
      if (z.mac || z.sn) {
        stage = "zoom";
        lines = z.lines;
        add({ mac, sn, lines }, stage);
      }
    }
  }

  if (small && (!(mac && sn) || P.conf(lines) < 0.95)) {
    const e = await linesOf(small, img);
    const [m2, s2] = P.ext(e.lines);
    if ((m2 || s2) && P.cmpRank(e.lines, lines) >= 0) {
      mac = m2 || mac;
      sn = s2 || sn;
      stage = "small";
      lines = e.lines;
      add({ mac, sn, lines }, stage);
    }
  }

  if (!(mac && sn) && Math.max(img.width, img.height) < 700) {
    const up = resize(img, img.width * 4, img.height * 4);
    const z = await linesOf(ocr, up);
    const [m2, s2] = P.ext(z.lines);
    if (m2 || s2) {
      mac = mac || m2;
      sn = sn || s2;
      stage = "up";
      lines = z.lines;
      add({ mac, sn, lines }, stage);
    }
  }

  // 各轮读数不一致时，补一轮放大后的高精度识别，凑够三票再投
  const macSet = new Set(cands.map((c) => c.mac).filter(Boolean));
  const snSet = new Set(cands.map((c) => c.sn).filter(Boolean));
  if (macSet.size > 1 || snSet.size > 1 || stage === "small") {
    const eng = small || ocr;
    const s80 = resize(img, Math.round(img.width * 0.8), Math.round(img.height * 0.8));
    const e = await linesOf(eng, s80);
    const [m4, s4] = P.ext(e.lines);
    add({ mac: m4, sn: s4, lines: e.lines }, "scale80");
  }

  const macV = voteField(cands, "mac");
  const snV = voteField(cands, "sn");
  const winner = cands.find((c) => (macV && c.mac === macV) || (snV && c.sn === snV)) || cands[0];

  return {
    mac: macV || mac || null,
    sn: snV || sn || null,
    lines: winner ? winner.lines : lines,
    stage: winner ? winner.tag : stage,
    rotated,
    votes: cands.map((c) => [c.tag, c.mac, c.sn, +P.conf(c.lines).toFixed(3)]),
  };
}
