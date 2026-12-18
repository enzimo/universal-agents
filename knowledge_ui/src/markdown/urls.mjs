/**
 * Shared URL and image source allowlists used across the editorial reader,
 * Markdown codec, TipTap link extension, and DOMPurify sanitizer (C03).
 *
 * Mirrors knowledge_base/export_html.py:is_safe_export_url so browser rendering
 * and offline static HTML export enforce the exact same link-scheme policy.
 */

export const ALLOWED_LINK_SCHEMES = Object.freeze(new Set(["http:", "https:", "mailto:"]));
export const LINK_REL = "noopener noreferrer";

const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;
const SCHEME_PREFIX_RE = /^([a-zA-Z][a-zA-Z0-9+.-]*:)/;
const SAFE_DATA_IMAGE_RE = /^data:image\/(png|jpeg|jpg|gif|webp);base64,[A-Za-z0-9+/]+=*$/i;
const SAFE_BLOB_URL_RE = /^blob:(?:https?:\/\/[^\s]+|null)\/[^\s]+$/i;

/**
 * Returns true when `rawHref` is safe for an anchor link:
 * `http:`, `https:`, `mailto:`, or a same-origin relative/fragment path.
 * Rejects control characters, protocol-relative URLs (`//...`), and active
 * schemes (`javascript:`, `vbscript:`, `data:`, `file:`, etc.).
 */
export function isSafeLinkHref(rawHref) {
  const candidate = String(rawHref ?? "").trim();
  if (!candidate) return false;
  if (CONTROL_CHAR_RE.test(candidate)) return false;
  if (candidate.startsWith("//") || candidate.startsWith("/\\") || candidate.startsWith("\\")) {
    return false;
  }
  const schemeMatch = SCHEME_PREFIX_RE.exec(candidate);
  if (!schemeMatch) return true;
  return ALLOWED_LINK_SCHEMES.has(schemeMatch[1].toLowerCase());
}

/**
 * Returns true when `rawSrc` is safe for an `<img>` element under the
 * `/knowledge` CSP (`img-src 'self' data: blob:`):
 * raster base64 `data:image/*` (never SVG) or local `blob:`.
 * Rejects root-relative/relative paths (until Phase 2 adds a dedicated media
 * prefix), external `http:`/`https:` URLs, and active schemes (F15).
 */
export function isSafeImageSrc(rawSrc) {
  const candidate = String(rawSrc ?? "").trim();
  if (!candidate) return false;
  if (CONTROL_CHAR_RE.test(candidate)) return false;
  if (candidate.startsWith("//") || candidate.startsWith("/\\") || candidate.startsWith("\\")) {
    return false;
  }
  const schemeMatch = SCHEME_PREFIX_RE.exec(candidate);
  if (!schemeMatch) return false;
  const scheme = schemeMatch[1].toLowerCase();
  if (scheme === "data:") return SAFE_DATA_IMAGE_RE.test(candidate);
  if (scheme === "blob:") return SAFE_BLOB_URL_RE.test(candidate);
  return false;
}

/**
 * Returns true when `href` uses an external web scheme (`http:` or `https:`)
 * that should carry `rel="noopener noreferrer"`.
 */
export function isExternalHttpHref(rawHref) {
  const candidate = String(rawHref ?? "").trim();
  return /^https?:/i.test(candidate);
}
