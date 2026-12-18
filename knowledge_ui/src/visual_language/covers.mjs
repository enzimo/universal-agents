/**
 * Deterministic seeded SVG cover generators mirroring `visual_language/components.py`
 * and `/home/node/projects/kb-design-concepts/src.html` (C20).
 */

import { loadRegistry } from "./registry.mjs";

function clamp(value, lo, hi) {
  return Math.max(lo, Math.min(hi, value));
}

/**
 * Deterministic Mulberry32 PRNG matching Python `_mulberry32` and `src.html:rng(seed)`.
 * Iterates Unicode code points and hashes each character's first UTF-16 code unit.
 */
export function mulberry32(seed) {
  let a = 0;
  for (const ch of String(seed)) {
    a = (Math.imul(a, 31) + ch.charCodeAt(0)) >>> 0;
  }
  return function next() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a) >>> 0;
    t = (((t + Math.imul(t ^ (t >>> 7), 61 | t)) >>> 0) ^ t) >>> 0;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hexToHsl(hexColor) {
  const r = Number.parseInt(hexColor.slice(1, 3), 16) / 255;
  const g = Number.parseInt(hexColor.slice(3, 5), 16) / 255;
  const b = Number.parseInt(hexColor.slice(5, 7), 16) / 255;
  const mx = Math.max(r, g, b);
  const mn = Math.min(r, g, b);
  let hue = 0;
  let sat = 0;
  const lightness = (mx + mn) / 2;
  if (mx !== mn) {
    const delta = mx - mn;
    sat = lightness > 0.5 ? delta / (2 - mx - mn) : delta / (mx + mn);
    if (mx === r) {
      hue = (g - b) / delta + (g < b ? 6 : 0);
    } else if (mx === g) {
      hue = (b - r) / delta + 2;
    } else {
      hue = (r - g) / delta + 4;
    }
    hue *= 60;
  }
  return [hue, sat * 100, lightness * 100];
}

function coverFacets({ hsl, dark, w, h, rand }) {
  const cols = 14;
  const rows = 5;
  const cw = w / cols;
  const rh = h / rows;
  const pts = [];
  for (let y = 0; y <= rows; y += 1) {
    const rowPts = [];
    for (let x = 0; x <= cols; x += 1) {
      const edge = x === 0 || x === cols || y === 0 || y === rows;
      const px = x * cw + (edge ? 0 : (rand() - 0.5) * cw * 0.8);
      const py = y * rh + (edge ? 0 : (rand() - 0.5) * rh * 0.8);
      rowPts.push([px, py]);
    }
    pts.push(rowPts);
  }
  const [hue, sat, lit] = hsl;
  const parts = [];
  for (let y = 0; y < rows; y += 1) {
    for (let x = 0; x < cols; x += 1) {
      const a = pts[y][x];
      const b = pts[y][x + 1];
      const c = pts[y + 1][x];
      const d = pts[y + 1][x + 1];
      const tris = rand() > 0.5 ? [[a, b, d], [a, d, c]] : [[a, b, c], [b, d, c]];
      for (const tri of tris) {
        const cx = (tri[0][0] + tri[1][0] + tri[2][0]) / 3;
        const cy = (tri[0][1] + tri[1][1] + tri[2][1]) / 3;
        const light = 1 - Math.hypot(cx / w - 0.28, cy / h - 0.1) * 0.9;
        const ll = clamp(
          (dark ? lit * 0.55 : lit) + light * (dark ? 26 : 30) - 10 + (rand() - 0.5) * 12,
          6,
          92,
        );
        const ss = clamp(sat * (0.75 + rand() * 0.35), 10, 95);
        const hh = hue + (rand() - 0.5) * 22 + (cx / w) * 28;
        const col = `hsl(${hh.toFixed(1)} ${ss.toFixed(1)}% ${ll.toFixed(1)}%)`;
        const coords = tri.map(([px, py]) => `${px.toFixed(1)},${py.toFixed(1)}`).join(" ");
        parts.push(`<polygon points="${coords}" fill="${col}" stroke="${col}" stroke-width="0.8"/>`);
      }
    }
  }
  return parts;
}

function coverTopo({ hsl, dark, w, h, rand }) {
  const [hue, sat, lit] = hsl;
  const bg = `hsl(${hue.toFixed(1)} ${(sat * 0.35).toFixed(1)}% ${dark ? 11 : 93}%)`;
  const stroke = `hsl(${hue.toFixed(1)} ${sat.toFixed(1)}% ${(dark ? 60 : lit * 0.8).toFixed(1)}%)`;
  const parts = [`<rect width="${w}" height="${h}" fill="${bg}"/>`];
  const centers = [
    [w * 0.22, h * 0.55],
    [w * 0.72, h * 0.3],
    [w * 0.95, h * 1.0],
  ];
  centers.forEach(([cx, cy], ci) => {
    const phase = rand() * 6;
    for (let k = 1; k < 15; k += 1) {
      const r0 = k * (ci === 2 ? 30 : 20);
      const segs = [];
      for (let deg = 0; deg <= 360; deg += 6) {
        const rad = (deg * Math.PI) / 180;
        const radLen =
          r0 *
          (1 +
            0.13 * Math.sin(3 * rad + phase + k * 0.15) +
            0.07 * Math.sin(5 * rad - phase) +
            0.04 * Math.sin(9 * rad + k));
        const cmd = deg === 0 ? "M" : "L";
        segs.push(
          `${cmd}${(cx + Math.cos(rad) * radLen * 1.6).toFixed(1)} ${(cy + Math.sin(rad) * radLen).toFixed(1)}`,
        );
      }
      const op = k % 5 === 0 ? "0.7" : "0.32";
      const sw = k % 5 === 0 ? "1.6" : "1";
      parts.push(
        `<path d="${segs.join("")}Z" fill="none" stroke="${stroke}" stroke-opacity="${op}" stroke-width="${sw}"/>`,
      );
    }
  });
  return parts;
}

function coverGrid({ hexColor, hsl, dark, w, h }) {
  const [hue] = hsl;
  const line = `hsl(${hue.toFixed(1)} ${dark ? 80 : 70}% ${dark ? 70 : 35}%)`;
  const bg = `hsl(${hue.toFixed(1)} ${dark ? 55 : 60}% ${dark ? 12 : 96}%)`;
  const parts = [`<rect width="${w}" height="${h}" fill="${bg}"/>`];
  for (let x = 0; x <= w; x += 24) {
    const op = x % 120 === 0 ? "0.18" : "0.07";
    parts.push(`<line x1="${x}" y1="0" x2="${x}" y2="${h}" stroke="${line}" stroke-opacity="${op}"/>`);
  }
  for (let y = 0; y <= h; y += 24) {
    const op = y % 120 === 0 ? "0.18" : "0.07";
    parts.push(`<line x1="0" y1="${y}" x2="${w}" y2="${y}" stroke="${line}" stroke-opacity="${op}"/>`);
  }
  const cx = w * 0.78;
  const cy = h * 0.5;
  parts.push(
    `<g fill="none" stroke="${hexColor}" stroke-width="1.6">` +
      `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="84"/>` +
      `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="52" stroke-dasharray="4 6"/>` +
      `<path d="M${(cx - 130).toFixed(1)} ${cy.toFixed(1)}H${(cx + 130).toFixed(1)}M${cx.toFixed(1)} ${(cy - 110).toFixed(1)}V${(cy + 110).toFixed(1)}"/>` +
      `<rect x="${(w * 0.1).toFixed(1)}" y="${(h * 0.36).toFixed(1)}" width="220" height="96" rx="4"/>` +
      `<path d="M${(w * 0.1 + 220).toFixed(1)} ${(h * 0.36 + 48).toFixed(1)}H${(cx - 84).toFixed(1)}" stroke-dasharray="6 6"/>` +
      `</g>`,
  );
  return parts;
}

function coverShapes({ hexColor, hsl, dark, w, h, rand }) {
  const [hue] = hsl;
  const ink = dark ? "#f4f4f4" : "#0a0a0a";
  const bg = dark ? "#0b0b0b" : "#f1efe9";
  const alt = `hsl(${((hue + 200) % 360).toFixed(1)} 45% ${dark ? 55 : 72}%)`;
  const x0 = w * (0.52 + rand() * 0.1);
  const parts = [
    `<rect width="${w}" height="${h}" fill="${bg}"/>`,
    `<circle cx="${x0.toFixed(1)}" cy="${(h * 0.62).toFixed(1)}" r="${(h * 0.62).toFixed(1)}" fill="${hexColor}"/>`,
    `<rect x="${(x0 + h * 0.3).toFixed(1)}" y="-10" width="${(w * 0.09).toFixed(1)}" height="${(h * 0.72).toFixed(1)}" fill="${ink}"/>`,
    `<path d="M${(w * 0.86).toFixed(1)} ${h} a${(h * 0.36).toFixed(1)} ${(h * 0.36).toFixed(1)} 0 0 1 ${(h * 0.72).toFixed(1)} 0z" fill="${alt}"/>`,
    `<rect x="${(w * 0.12).toFixed(1)}" y="${(h * 0.22).toFixed(1)}" width="${(w * 0.26).toFixed(1)}" height="10" fill="${ink}"/>`,
    `<rect x="${(w * 0.12).toFixed(1)}" y="${(h * 0.22 + 22).toFixed(1)}" width="${(w * 0.17).toFixed(1)}" height="10" fill="${ink}"/>`,
  ];
  for (let i = 0; i < 9; i += 1) {
    const lx = w * 0.12 + i * 18;
    parts.push(
      `<line x1="${lx.toFixed(1)}" y1="${(h * 0.62).toFixed(1)}" x2="${lx.toFixed(1)}" y2="${(h * 0.9).toFixed(1)}" stroke="${ink}" stroke-width="2"/>`,
    );
  }
  parts.push(
    `<circle cx="${(w * 0.42).toFixed(1)}" cy="${(h * 0.3).toFixed(1)}" r="16" fill="none" stroke="${ink}" stroke-width="3"/>`,
  );
  return parts;
}

function coverPixels({ hexColor, dark, w, h, rand }) {
  const bg = dark ? "#0b0d0b" : "#f3f4f0";
  const parts = [`<rect width="${w}" height="${h}" fill="${bg}"/>`];
  const cell = 15;
  const gap = 4;
  const step = cell + gap;
  const cols = Math.ceil(w / step);
  const rows = Math.ceil(h / step);
  for (let x = 0; x < cols; x += 1) {
    for (let y = 0; y < rows; y += 1) {
      const weight =
        Math.pow(rand(), 2.4) *
        (0.35 + 0.75 * Math.pow(Math.sin(x / 9 + y / 7), 2)) *
        ((x / (w / step)) * 0.8 + 0.3);
      if (weight < 0.05) continue;
      const op = Math.min(1, weight * 1.2 + 0.06);
      parts.push(
        `<rect x="${x * step + 6}" y="${y * step + 6}" width="${cell}" height="${cell}" rx="3" fill="${hexColor}" fill-opacity="${op.toFixed(2)}"/>`,
      );
    }
  }
  return parts;
}

function coverAurora({ hsl, seed, dark, w, h }) {
  const [hue, sat, lit] = hsl;
  const safeId = `vlb${String(seed).replace(/[^a-zA-Z0-9]/g, "").slice(0, 24)}`;
  const bg = `hsl(${hue.toFixed(1)} ${(sat * 0.5).toFixed(1)}% ${dark ? 12 : 92}%)`;
  const c1 = `hsl(${hue.toFixed(1)} ${sat.toFixed(1)}% ${lit.toFixed(1)}%)`;
  const c2 = `hsl(${((hue + 40) % 360).toFixed(1)} ${sat.toFixed(1)}% ${clamp(lit + 12, 0, 80).toFixed(1)}%)`;
  const c3 = `hsl(${(((hue - 50) % 360) + 360) % 360 === 360 ? "0.0" : ((((hue - 50) % 360) + 360) % 360).toFixed(1)} ${sat.toFixed(1)}% ${clamp(lit + 5, 0, 80).toFixed(1)}%)`;
  return [
    `<defs><filter id="${safeId}" x="-50%" y="-50%" width="200%" height="200%">` +
      `<feGaussianBlur stdDeviation="${(h / 7).toFixed(1)}"/></filter></defs>` +
      `<rect width="100%" height="100%" fill="${bg}"/>` +
      `<g filter="url(#${safeId})">` +
      `<circle cx="${(w * 0.2).toFixed(1)}" cy="${(h * 0.3).toFixed(1)}" r="${(h * 0.48).toFixed(1)}" fill="${c1}"/>` +
      `<circle cx="${(w * 0.55).toFixed(1)}" cy="${(h * 0.72).toFixed(1)}" r="${(h * 0.56).toFixed(1)}" fill="${c2}"/>` +
      `<circle cx="${(w * 0.86).toFixed(1)}" cy="${(h * 0.2).toFixed(1)}" r="${(h * 0.5).toFixed(1)}" fill="${c3}"/>` +
      `</g>`,
  ];
}

const COVER_RENDERERS = {
  facets: coverFacets,
  topo: coverTopo,
  grid: coverGrid,
  shapes: coverShapes,
  pixels: coverPixels,
  aurora: coverAurora,
};

/**
 * Render a deterministic decorative cover SVG for validated `cover` and `accent`.
 */
export function renderCoverSvg(
  cover,
  accent,
  seed,
  { dark = false, width = 1200, height = 300 } = {},
) {
  const registry = loadRegistry();
  if (cover === "none" || !Object.prototype.hasOwnProperty.call(registry.covers, cover)) {
    return "";
  }
  const renderer = COVER_RENDERERS[cover];
  if (!renderer) return "";
  const accents = registry.accents;
  const hexColor = Object.prototype.hasOwnProperty.call(accents, accent)
    ? accents[accent].hex
    : accents.indigo.hex;
  const w = Math.max(120, Math.min(2400, Math.trunc(Number(width))));
  const h = Math.max(60, Math.min(800, Math.trunc(Number(height))));
  const parts = renderer({
    hexColor,
    hsl: hexToHsl(hexColor),
    seed,
    dark: Boolean(dark),
    w,
    h,
    rand: mulberry32(seed),
  });
  return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="xMidYMid slice" aria-hidden="true">${parts.join("")}</svg>`;
}
