// mx7ed.py 的 JS 移植：从 OCR 行里抠 MAC / 序列号。
// lines 统一为 [{y, text, score}]，按 y 升序。

const HEX = new Set("0123456789ABCDEF".split(""));
const M1 = { O: "0", Q: "0", D: "0", I: "1", L: "1", S: "5", Z: "2", G: "6", T: "7", B: "8" };
const M2 = { O: "0", I: "1", L: "1" };
const LM = ["蓝牙地址", "MAC地址", "MAC 地址"];
const LS = ["序列号", "SN"];
const MK = ["重置密码", "蓝牙地址", "MAC地址", "序列号", "关闭密码", "SN"];
const CLK = /^\d{1,2}[:：]\d{2}$/;

export const lt = (s) => s.replace(/[^0-9A-Za-z]/g, "").toUpperCase();
const noise = (t) => t.includes(":") || t.includes("：") || t.includes(" ");
const onlySn = (s) => s.replace(/[^0-9A-Z/]/g, "").toUpperCase();

function fill(t, lines, y, x0, x1) {
  const need = 20 - t.length;
  if (need <= 0) return t;
  const exact = [], loose = [];
  for (const ln of lines) {
    if (noise(ln.text)) continue;
    const frag = lt(ln.text);
    if (!/^\d+$/.test(frag)) continue;
    // 补尾巴的碎片必须和序列号在同一列附近，避免抓到别处的水印/时间残片
    if (x0 != null && x1 != null && ln.x0 != null && ln.x1 != null) {
      const overlap = Math.min(x1, ln.x1) - Math.max(x0, ln.x0);
      const width = Math.max(1, ln.x1 - ln.x0);
      if (overlap < width * 0.3) continue;
    }
    const d = y == null ? 0 : Math.abs(ln.y - y);
    if (frag.length === need) exact.push([d, frag]);
    else if (frag.length < need) loose.push([d, frag]);
  }
  if (exact.length) {
    // 有多个同长度候选时，取最近的一条；但如果次近的和它离得一样近（说明有歧义），宁可不补
    exact.sort((a, b) => a[0] - b[0]);
    if (exact.length > 1 && exact[1][0] - exact[0][0] < 0.5 * Math.max(1, Math.abs(exact[0][0]) + 1)) {
      return t;
    }
    return t + exact[0][1];
  }
  if (loose.length) {
    loose.sort((a, b) => a[0] - b[0]);
    return (t + loose[0][1]).slice(0, 20);
  }
  return t;
}

export function cmac(s) {
  const t = lt(s);
  if (t.length !== 12) return null;
  let out = "";
  for (const ch of t) {
    if (HEX.has(ch)) out += ch;
    else if (M1[ch]) out += M1[ch];
    else return null;
  }
  return out;
}

function valid(t) {
  if (!t || t.length !== 20) return null;
  if (t[5] !== "/") t = t.slice(0, 5) + "/" + t.slice(6);
  t = t
    .split("")
    .map((c, i) => (i > 5 && M2[c] ? M2[c] : c))
    .join("");
  return /^\d{5}\/[0-9A-Z]{14}$/.test(t) ? t : null;
}

export function csn(parts, lines, y, x0, x1) {
  const head = onlySn(parts[0] || "");
  if (head.length >= 6 && head.length < 20 && lines) {
    const done = valid(fill(head, lines, y, x0, x1));
    if (done) return done;
  }
  let t = onlySn(parts.join(""));
  if (t.length > 20) return null;
  if (t.length >= 6 && t.length < 20 && lines) t = fill(t, lines, y, x0, x1);
  return valid(t);
}

function hx(s) {
  const t = lt(s);
  let out = "";
  for (const ch of t) {
    if (HEX.has(ch)) out += ch;
    else if (M1[ch]) out += M1[ch];
    else return null;
  }
  return out;
}

function hit(text, labels) {
  for (const L of labels) {
    const i = text.indexOf(L);
    if (i >= 0) return [L, text.slice(i + L.length)];
    if (L === "SN" && text.trim().toUpperCase() === "SN") return [L, ""];
  }
  return [null, null];
}

function frags(lines) {
  const out = [];
  lines.forEach((ln, i) => {
    const t = ln.text.trim();
    if (!t.includes(":") && !t.includes("：")) return;
    if (CLK.test(t)) return;
    const h = hx(t);
    if (!h || h.length < 2) return;
    const groups = t.replace(/^[:：]+|[:：]+$/g, "").split(/[:：]/).length;
    out.push([-groups, i, h]);
  });
  out.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return out.map((x) => x[2]);
}

export function stitch(lines) {
  let acc = "";
  for (const h of frags(lines)) {
    acc += h;
    if (acc.length >= 12) return cmac(acc.slice(0, 12));
  }
  return null;
}

function near(lines, i) {
  const [, rest] = hit(lines[i].text, LM);
  let acc = hx(rest) || "";
  for (const t2 of lines.slice(i + 1, i + 6)) {
    if (acc.length >= 12) break;
    if (!t2.text.includes(":") && !t2.text.includes("：")) continue;
    const frag = hx(t2.text);
    if (!frag) continue;
    acc += frag;
  }
  if (acc.length < 12) {
    acc = hx(rest) || "";
    for (const t2 of lines.slice(i + 1, i + 5)) {
      if (acc.length >= 12) break;
      const frag = hx(t2.text);
      if (!frag) break;
      acc += frag;
    }
  }
  return acc.length >= 12 ? acc.slice(0, 12) : null;
}

export function byLabel(lines) {
  let mac = null, sn = null;
  for (let i = 0; i < lines.length; i++) {
    const t = lines[i].text;
    if (mac === null) {
      const [L] = hit(t, LM);
      if (L) {
        const acc = near(lines, i);
        mac = acc ? cmac(acc) : stitch(lines);
      }
    }
    if (sn === null) {
      const [L, rest] = hit(t, LS);
      if (L) {
        const head = onlySn(rest);
        const parts = head ? [head] : [];
        for (const t2 of lines.slice(i + 1, i + 5)) {
          if (parts.join("").replace(/\//g, "").length >= 19) break;
          if (noise(t2.text)) continue;
          const frag = onlySn(t2.text);
          if (!frag) break;
          parts.push(frag);
        }
        if (parts.length) sn = csn(parts, lines, lines[i].y, lines[i].x0, lines[i].x1);
      }
    }
  }
  return [mac, sn];
}

function fmac(lines) {
  for (const ln of lines) {
    const t = hx(ln.text);
    if (t && t.length === 12) return cmac(t);
  }
  for (let i = 0; i < lines.length; i++) {
    let acc = "";
    for (let j = i; j < Math.min(i + 4, lines.length); j++) {
      const t = hx(lines[j].text);
      if (!t) break;
      acc += t;
      if (acc.length === 12) return cmac(acc);
      if (acc.length > 12) break;
    }
  }
  return null;
}

export function extGlobal(lines) {
  const mac = fmac(lines);
  let sn = null;
  for (let i = 0; i < lines.length; i++) {
    if (sn !== null) break;
    const txt = lines[i].text;
    if (!txt.includes("/") || lt(txt).length < 6) continue;
    const parts = [txt];
    for (const t2 of lines.slice(i + 1, i + 6)) {
      if (parts.join("").replace(/\//g, "").length >= 19) break;
      if (noise(t2.text)) continue;
      const frag = lt(t2.text);
      if (frag.length >= 2 && /^[0-9A-Za-z]{2,16}$/.test(frag)) parts.push(frag);
    }
    sn = csn(parts, lines, lines[i].y, lines[i].x0, lines[i].x1);
  }
  return [mac, sn];
}

export function ext(lines) {
  const [mac, sn] = byLabel(lines);
  if (mac && sn) return [mac, sn];
  const [m2, s2] = extGlobal(lines);
  return [mac || m2, sn || s2];
}

function yOf(lines, needle) {
  for (const ln of lines) if (ln.text.includes(needle)) return ln.y;
  return null;
}

export function flipped(lines) {
  const a = yOf(lines, "关闭密码");
  const b = yOf(lines, "蓝牙地址");
  if (a === null || b === null) return false;
  return a < b;
}

export function oscore(lines) {
  const [mac, sn] = ext(lines);
  const text = lines.map((l) => l.text).join(" ");
  let score = (mac ? 2 : 0) + (sn ? 2 : 0);
  for (const m of MK) if (text.includes(m)) score += 0.2;
  if (flipped(lines)) score -= 1;
  return score;
}

export function conf(lines) {
  if (!lines.length) return 0;
  return lines.reduce((a, l) => a + l.score, 0) / lines.length;
}

export function rank(lines) {
  const [mac, sn] = ext(lines);
  return [Number(Boolean(mac)) + Number(Boolean(sn)), oscore(lines), conf(lines)];
}

export function cmpRank(a, b) {
  for (let i = 0; i < 3; i++) {
    if (a[i] > b[i]) return 1;
    if (a[i] < b[i]) return -1;
  }
  return 0;
}

const enc = new TextEncoder();
const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");

export async function code(mac, sn, order = "old") {
  const s = order === "old" ? mac + sn + "XIAOMI" : sn + mac + "XIAOMI";
  const digest = await crypto.subtle.digest("SHA-256", enc.encode(s));
  const bytes = new Uint8Array(digest).slice(0, 10);
  return Array.from(bytes, (b) => String(b % 10)).join("");
}

export { hex };
