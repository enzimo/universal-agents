/**
 * Reading preferences (theme, font, width) and URL navigation state for `/knowledge`.
 *
 * Preferences persist in `localStorage` with safe fallbacks when storage is blocked.
 * URLs encode only space, page slug, optional revision, and workspace view — never
 * person identifiers or authentication tokens.
 */

export const PREFERENCES_STORAGE_KEY = "ua.knowledge.workspace.prefs.v1";

export const THEMES = Object.freeze([
  { id: "paper", label: "Paper" },
  { id: "ink", label: "Ink" },
  { id: "sepia", label: "Warm Sepia" },
  { id: "contrast", label: "High Contrast" },
]);

export const FONTS = Object.freeze([
  { id: "sans", label: "Sans" },
  { id: "serif", label: "Serif" },
]);

export const WIDTHS = Object.freeze([
  { id: "normal", label: "Normal" },
  { id: "wide", label: "Wide" },
]);

const VALID_THEMES = new Set(THEMES.map(t => t.id));
const VALID_FONTS = new Set(FONTS.map(f => f.id));
const VALID_WIDTHS = new Set(WIDTHS.map(w => w.id));
const VALID_SPACES = new Set(["team", "personal"]);
const VALID_VIEWS = new Set(["article", "proposals", "health"]);

export const DEFAULT_PREFERENCES = Object.freeze({
  theme: "paper",
  font: "sans",
  width: "normal",
});

export function normalizePreferences(raw) {
  const src = raw && typeof raw === "object" ? raw : {};
  return {
    theme: VALID_THEMES.has(src.theme) ? src.theme : DEFAULT_PREFERENCES.theme,
    font: VALID_FONTS.has(src.font) ? src.font : DEFAULT_PREFERENCES.font,
    width: VALID_WIDTHS.has(src.width) ? src.width : DEFAULT_PREFERENCES.width,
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

export function applyPreferencesToDocument(prefs, doc = globalThis.document) {
  const normalized = normalizePreferences(prefs);
  const root = doc?.documentElement;
  if (!root || typeof root.setAttribute !== "function") return normalized;
  root.setAttribute("data-theme", normalized.theme);
  root.setAttribute("data-font", normalized.font);
  root.setAttribute("data-width", normalized.width);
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

export function formatLocalTime(isoUtc) {
  const raw = String(isoUtc || "").trim();
  if (!raw) return "Unknown";
  const date = new Date(raw);
  if (Number.isNaN(date.getTime())) return "Unknown";
  try {
    return new Intl.DateTimeFormat(undefined, {
      year: "numeric",
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
    }).format(date);
  } catch {
    return date.toISOString();
  }
}

export function formatEditorName(editor) {
  if (!editor || typeof editor !== "object") return "Unknown";
  if (editor.label) return String(editor.label);
  if (editor.agent_type) return String(editor.agent_type);
  if (editor.kind === "person") return "Person";
  if (editor.kind === "system") return "System";
  return "Unknown";
}
