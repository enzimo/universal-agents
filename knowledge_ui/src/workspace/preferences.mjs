/**
 * Reading preferences (appearance, reading width, text size, panel visibility,
 * page-design override, high contrast) and URL navigation state for `/knowledge`.
 *
 * Preferences persist per browser in `localStorage` with safe fallbacks when
 * storage is blocked or contains corrupt data. Reader preferences always take
 * priority over any page's `design:` front matter. URLs encode only space,
 * page slug, optional revision, and workspace view — never person identifiers
 * or authentication tokens.
 */

import { localTimeFormatter } from "../../../assistant_gateway/onboarding_web/assets/settings_support.mjs";

export const PREFERENCES_STORAGE_KEY = "ua.knowledge.workspace.prefs.v2";

/**
 * Below this width the sidebar stops sharing the row with the article and
 * becomes a navigation drawer opened from the top bar. Must match the
 * `@media (max-width: 780px)` drawer rules in `styles/workspace.css`.
 */
export const NARROW_LAYOUT_MEDIA_QUERY = "(max-width: 780px)";

export function isNarrowLayout(win = globalThis.window) {
  return Boolean(
    win && typeof win.matchMedia === "function" && win.matchMedia(NARROW_LAYOUT_MEDIA_QUERY).matches,
  );
}

/** Display name of a knowledge space ("Team" or "Personal"). */
export function spaceLabel(space) {
  return space === "personal" ? "Personal" : "Team";
}

export const APPEARANCE_MODES = Object.freeze([
  Object.freeze({ id: "light", label: "Light" }),
  Object.freeze({ id: "dark", label: "Dark" }),
  Object.freeze({ id: "system", label: "System" }),
]);

export const READING_WIDTHS = Object.freeze([
  Object.freeze({ id: "page", label: "Page's choice", bars: Object.freeze([50, 62, 40]) }),
  Object.freeze({ id: "comfortable", label: "Comfortable", bars: Object.freeze([46, 52, 38]) }),
  Object.freeze({ id: "wide", label: "Wide", bars: Object.freeze([70, 76, 60]) }),
  Object.freeze({ id: "full", label: "Full", bars: Object.freeze([90, 94, 84]) }),
]);

export const TEXT_SIZES = Object.freeze([
  Object.freeze({ id: "s", label: "A−", title: "Small text", scale: 0.9 }),
  Object.freeze({ id: "m", label: "A", title: "Medium text", scale: 1 }),
  Object.freeze({ id: "l", label: "A+", title: "Large text", scale: 1.12 }),
]);

const VALID_MODES = new Set(APPEARANCE_MODES.map(m => m.id));
const VALID_WIDTHS = new Set(READING_WIDTHS.map(w => w.id));
const VALID_SIZES = new Set(TEXT_SIZES.map(s => s.id));
const VALID_SPACES = new Set(["team", "personal"]);
const VALID_VIEWS = new Set(["article", "proposals", "health"]);

const PAGE_LAYOUT_METRICS = Object.freeze({
  essay: Object.freeze({ measure: "64ch", layoutMax: "1180px" }),
  reference: Object.freeze({ measure: "72ch", layoutMax: "1240px" }),
  wide: Object.freeze({ measure: "96ch", layoutMax: "1400px" }),
});

const READER_WIDTH_METRICS = Object.freeze({
  comfortable: Object.freeze({ measure: "66ch", layoutMax: "1240px" }),
  wide: Object.freeze({ measure: "112ch", layoutMax: "1760px" }),
  full: Object.freeze({ measure: "100%", layoutMax: "100%" }),
});

const SIZE_SCALES = Object.freeze({
  s: 0.9,
  m: 1,
  l: 1.12,
});

export const DEFAULT_PREFERENCES = Object.freeze({
  mode: "light",
  width: "wide",
  size: "m",
  sidebar: true,
  rail: true,
  designs: true,
  highContrast: false,
  singleKeyShortcuts: true,
});

export function normalizePreferences(raw) {
  const src = raw && typeof raw === "object" ? raw : {};
  return {
    mode: VALID_MODES.has(src.mode) ? src.mode : DEFAULT_PREFERENCES.mode,
    width: VALID_WIDTHS.has(src.width) ? src.width : DEFAULT_PREFERENCES.width,
    size: VALID_SIZES.has(src.size) ? src.size : DEFAULT_PREFERENCES.size,
    sidebar: typeof src.sidebar === "boolean" ? src.sidebar : DEFAULT_PREFERENCES.sidebar,
    rail: typeof src.rail === "boolean" ? src.rail : DEFAULT_PREFERENCES.rail,
    designs: typeof src.designs === "boolean" ? src.designs : DEFAULT_PREFERENCES.designs,
    highContrast:
      typeof src.highContrast === "boolean" ? src.highContrast : DEFAULT_PREFERENCES.highContrast,
    singleKeyShortcuts:
      typeof src.singleKeyShortcuts === "boolean"
        ? src.singleKeyShortcuts
        : DEFAULT_PREFERENCES.singleKeyShortcuts,
  };
}

export function loadPreferences(storage = globalThis.localStorage) {
  if (!storage || typeof storage.getItem !== "function") {
    return { ...DEFAULT_PREFERENCES };
  }
  try {
    const raw = storage.getItem(PREFERENCES_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_PREFERENCES };
    return normalizePreferences(JSON.parse(raw));
  } catch {
    return { ...DEFAULT_PREFERENCES };
  }
}

export function savePreferences(prefs, storage = globalThis.localStorage) {
  const normalized = normalizePreferences(prefs);
  if (storage && typeof storage.setItem === "function") {
    try {
      storage.setItem(PREFERENCES_STORAGE_KEY, JSON.stringify(normalized));
    } catch {
      // Ignore storage quota / private-browsing errors.
    }
  }
  return normalized;
}

export function resolveColorMode(mode, win = globalThis.window) {
  if (mode === "dark") return "dark";
  if (mode === "light") return "light";
  if (mode === "system") {
    try {
      if (typeof win?.matchMedia === "function" && win.matchMedia("(prefers-color-scheme: dark)").matches) {
        return "dark";
      }
    } catch {
      // Fall back to light if matchMedia is unavailable.
    }
    return "light";
  }
  return "light";
}

export function prefersSystemHighContrast(win = globalThis.window) {
  try {
    if (typeof win?.matchMedia === "function" && win.matchMedia("(prefers-contrast: more)").matches) {
      return true;
    }
  } catch {
    // Ignore matchMedia errors in non-browser environments.
  }
  return false;
}

export function resolveHighContrast(highContrast, win = globalThis.window) {
  if (highContrast === true) return true;
  return prefersSystemHighContrast(win);
}

export function resolveHighContrastSwitchState(prefs, win = globalThis.window) {
  const normalized = normalizePreferences(prefs);
  const systemForced = prefersSystemHighContrast(win);
  return {
    checked: Boolean(normalized.highContrast || systemForced),
    disabled: systemForced,
    systemForced,
    description: systemForced
      ? "On because your system asks for more contrast"
      : "stronger borders and clearer ink",
  };
}

export function resolveMermaidTheme(prefs, win = globalThis.window) {
  const normalized = normalizePreferences(prefs);
  const colorMode = resolveColorMode(normalized.mode, win);
  const systemHighContrast = prefersSystemHighContrast(win);
  const highContrast = normalized.highContrast === true || systemHighContrast;
  if (highContrast) {
    return colorMode === "dark" ? "high-contrast-dark" : "high-contrast-light";
  }
  return colorMode;
}

export function cycleReadingWidth(currentWidth) {
  const index = READING_WIDTHS.findIndex(item => item.id === currentWidth);
  const next = READING_WIDTHS[(index + 1) % READING_WIDTHS.length];
  return { width: next.id, label: next.label };
}

/**
 * Compute the effective reading presentation after applying reader preferences
 * over an optional page `design` object. Reader preferences always win:
 * - Appearance (`mode`) determines light/dark for every page.
 * - High contrast overrides page surface and rule tokens.
 * - Turning `designs` off suppresses the page's design completely.
 * - Any width other than `"page"` overrides the page's `layout` width.
 */
export function resolveEffectiveReadingState(prefs, pageDesign = null, win = globalThis.window) {
  const normalized = normalizePreferences(prefs);
  const colorMode = resolveColorMode(normalized.mode, win);
  const systemHighContrast = prefersSystemHighContrast(win);
  const highContrast = normalized.highContrast === true || systemHighContrast;
  const activeDesign =
    normalized.designs && pageDesign && typeof pageDesign === "object" ? pageDesign : null;

  let metrics;
  if (normalized.width === "page") {
    const layoutKey = activeDesign?.layout;
    metrics = PAGE_LAYOUT_METRICS[layoutKey] || PAGE_LAYOUT_METRICS.reference;
  } else {
    metrics = READER_WIDTH_METRICS[normalized.width] || READER_WIDTH_METRICS.wide;
  }

  return {
    prefs: normalized,
    colorMode,
    highContrast,
    systemHighContrast,
    width: normalized.width,
    measure: metrics.measure,
    layoutMax: metrics.layoutMax,
    size: normalized.size,
    sizeScale: SIZE_SCALES[normalized.size] ?? 1,
    sidebar: normalized.sidebar,
    rail: normalized.rail,
    designsEnabled: normalized.designs,
    activeDesign,
    mermaidTheme: resolveMermaidTheme(normalized, win),
  };
}

export function applyPreferencesToDocument(
  prefs,
  doc = globalThis.document,
  win = doc?.defaultView || globalThis.window,
) {
  const normalized = normalizePreferences(prefs);
  const root = doc?.documentElement;
  if (!root || typeof root.setAttribute !== "function") return normalized;

  const colorMode = resolveColorMode(normalized.mode, win);
  const systemHighContrast = prefersSystemHighContrast(win);
  const highContrast = normalized.highContrast === true || systemHighContrast;

  root.setAttribute("data-color-mode", colorMode);
  root.setAttribute("data-color-pref", normalized.mode);
  root.setAttribute("data-width", normalized.width);
  root.setAttribute("data-size", normalized.size);
  root.setAttribute("data-sidebar", normalized.sidebar ? "on" : "off");
  root.setAttribute("data-rail", normalized.rail ? "on" : "off");
  root.setAttribute("data-designs", normalized.designs ? "on" : "off");
  root.setAttribute("data-vl-contrast", highContrast ? "high" : "normal");
  return normalized;
}

export function parseLocationState(search = "") {
  const params = new URLSearchParams(String(search || "").replace(/^\?/, ""));
  const rawView = String(params.get("view") || "article").trim().toLowerCase();
  const view = VALID_VIEWS.has(rawView) ? rawView : "article";
  const rawSpace = String(params.get("space") || "team").trim().toLowerCase();
  const space = VALID_SPACES.has(rawSpace) ? rawSpace : "team";
  const page = String(params.get("page") || "").trim() || "home";
  const revNum = Number.parseInt(String(params.get("revision") || ""), 10);
  const revision = Number.isInteger(revNum) && revNum > 0 ? revNum : null;
  return { view, space, page, revision };
}

export function formatLocationUrl({ view = "article", space = "team", page = "home", revision = null } = {}) {
  const params = new URLSearchParams();
  const safeView = VALID_VIEWS.has(view) ? view : "article";
  const safeSpace = VALID_SPACES.has(space) ? space : "team";
  if (safeView !== "article") {
    params.set("view", safeView);
    if (safeView === "health") params.set("space", safeSpace);
  } else {
    params.set("space", safeSpace);
    params.set("page", String(page || "home").trim() || "home");
    if (Number.isInteger(revision) && revision > 0) {
      params.set("revision", String(revision));
    }
  }
  const qs = params.toString();
  return qs ? `/knowledge?${qs}` : "/knowledge";
}

export function titleFromSlug(slug) {
  const cleaned = String(slug || "")
    .trim()
    .replace(/[-_]+/g, " ")
    .replace(/\s+/g, " ");
  if (!cleaned) return "";
  return cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
}

const defaultTimeFormatter = localTimeFormatter();

export function formatLocalTime(isoUtc) {
  return defaultTimeFormatter(isoUtc);
}

export function formatEditorName(editor) {
  if (!editor || typeof editor !== "object") return "Unknown";
  if (editor.label) return String(editor.label);
  if (editor.agent_type) return String(editor.agent_type);
  if (editor.kind === "person") return "Person";
  if (editor.kind === "system") return "System";
  return "Unknown";
}
