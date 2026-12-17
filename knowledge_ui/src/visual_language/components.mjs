/**
 * Trusted validation and semantic HTML rendering for the 10 shared visual-language
 * components, mirroring `visual_language/components.py`.
 *
 * Every output uses semantic HTML and structural `data-vl-*` attributes only —
 * never `style`, `class`, `id`, inline event handlers, scripts, or external
 * image URLs.
 */

import { loadRegistry } from "./registry.mjs";
import {
  YamlSubsetError,
  hasLoneSurrogate,
  parseYamlSubset,
  stripAsciiWhitespace,
} from "./yamlSubset.mjs";

const DISALLOWED_URL_CHAR_RE =
  /[\u0000-\u001f\u007f\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]/;
const SCHEME_PREFIX_RE = /^([a-zA-Z][a-zA-Z0-9+.-]*:)/;
const ALLOWED_LINK_SCHEMES = new Set(["http:", "https:", "mailto:"]);
const SAFE_DATA_IMAGE_RE = /^data:image\/(png|jpeg|jpg|gif|webp);base64,[A-Za-z0-9+/]+=*$/i;
const SAFE_BLOB_URL_RE = /^blob:(?:https?:\/\/[^\s]+|null)\/[^\s]+$/i;
const PLAIN_INT_RE = /^(?:0|[1-9][0-9]*)$/;
const EXTERNAL_HTTP_RE = /^https?:/i;

const INFOBOX_STATUS_LABELS = {
  current: "Current",
  draft: "Draft",
  warning: "Warning",
  archived: "Archived",
};
const TIMELINE_STATUS_LABELS = {
  done: "Done",
  current: "Current",
  upcoming: "Upcoming",
};

export class ComponentValidationError extends Error {
  constructor(message) {
    super(message);
    this.name = "ComponentValidationError";
  }
}

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/**
 * Deterministic HTML text/attribute escaping identical to Python's `escape_html`.
 */
export function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/**
 * Return true when `rawHref` uses an allowed link scheme or safe relative path.
 */
export function isSafeLinkHref(rawHref) {
  if (typeof rawHref !== "string") return false;
  const candidate = stripAsciiWhitespace(rawHref);
  if (!candidate) return false;
  const maxChars = Number(loadRegistry().limits.link_href_max_chars);
  if (
    candidate.length > maxChars ||
    DISALLOWED_URL_CHAR_RE.test(candidate) ||
    hasLoneSurrogate(candidate)
  ) {
    return false;
  }
  if (
    candidate.startsWith("//") ||
    candidate.startsWith("/\\") ||
    candidate.startsWith("\\")
  ) {
    return false;
  }
  const match = SCHEME_PREFIX_RE.exec(candidate);
  if (!match) return true;
  return ALLOWED_LINK_SCHEMES.has(match[1].toLowerCase());
}

/**
 * Return true when `rawHref` starts with `http:` or `https:`.
 */
export function isExternalHttpHref(rawHref) {
  return typeof rawHref === "string" && EXTERNAL_HTTP_RE.test(stripAsciiWhitespace(rawHref));
}

/**
 * Return true when `rawSrc` is a bounded base64 raster `data:image/` URL
 * (plus `blob:` when `allowBlob` is true).
 */
export function isSafeImageSrc(rawSrc, { allowBlob = false } = {}) {
  if (typeof rawSrc !== "string") return false;
  const candidate = stripAsciiWhitespace(rawSrc);
  if (!candidate) return false;
  const maxChars = Number(loadRegistry().limits.image_src_max_chars);
  if (
    candidate.length > maxChars ||
    DISALLOWED_URL_CHAR_RE.test(candidate) ||
    hasLoneSurrogate(candidate)
  ) {
    return false;
  }
  if (
    candidate.startsWith("//") ||
    candidate.startsWith("/\\") ||
    candidate.startsWith("\\")
  ) {
    return false;
  }
  const match = SCHEME_PREFIX_RE.exec(candidate);
  if (!match) return false;
  const scheme = match[1].toLowerCase();
  if (scheme === "data:") {
    return SAFE_DATA_IMAGE_RE.test(candidate);
  }
  if (allowBlob && scheme === "blob:") {
    return SAFE_BLOB_URL_RE.test(candidate);
  }
  return false;
}

function validateStringField(value, { fieldPath, minLength = 0, maxLength = 4000 }) {
  if (typeof value !== "string") {
    throw new ComponentValidationError(`Field '${fieldPath}' must be a string.`);
  }
  if (value.length > maxLength) {
    throw new ComponentValidationError(
      `Field '${fieldPath}' exceeds the maximum length of ${maxLength} characters.`,
    );
  }
  const cleaned = stripAsciiWhitespace(value);
  if (cleaned.length < minLength) {
    throw new ComponentValidationError(`Field '${fieldPath}' must not be empty.`);
  }
  return cleaned;
}

function validateEnumField(value, { fieldPath, allowed }) {
  if (typeof value !== "string") {
    throw new ComponentValidationError(
      `Field '${fieldPath}' must be one of: ${allowed.join(", ")}.`,
    );
  }
  const cleaned = stripAsciiWhitespace(value);
  if (!allowed.includes(cleaned)) {
    throw new ComponentValidationError(
      `Invalid value '${cleaned}' for '${fieldPath}'. Choose one of: ${allowed.join(", ")}.`,
    );
  }
  return cleaned;
}

function validateBooleanField(value, { fieldPath }) {
  if (typeof value === "boolean") return value;
  if (typeof value === "string") {
    const cleaned = stripAsciiWhitespace(value);
    if (cleaned === "true") return true;
    if (cleaned === "false") return false;
  }
  throw new ComponentValidationError(`Field '${fieldPath}' must be true or false.`);
}

function validateIntegerField(value, { fieldPath, minVal, maxVal }) {
  if (typeof value === "boolean") {
    throw new ComponentValidationError(`Field '${fieldPath}' must be a whole number.`);
  }
  let num;
  if (typeof value === "number" && Number.isInteger(value)) {
    num = value;
  } else if (typeof value === "string" && PLAIN_INT_RE.test(stripAsciiWhitespace(value))) {
    num = Number.parseInt(stripAsciiWhitespace(value), 10);
  } else {
    throw new ComponentValidationError(`Field '${fieldPath}' must be a whole number.`);
  }
  if (minVal != null && num < minVal) {
    throw new ComponentValidationError(`Field '${fieldPath}' must be at least ${minVal}.`);
  }
  if (maxVal != null && num > maxVal) {
    throw new ComponentValidationError(`Field '${fieldPath}' must be at most ${maxVal}.`);
  }
  return num;
}

function validateLinkUrlField(value, spec, { fieldPath }) {
  if (typeof value !== "string") {
    throw new ComponentValidationError(`Field '${fieldPath}' must be a URL string.`);
  }
  const cleaned = stripAsciiWhitespace(value);
  const maxLen = Number(spec.max_length ?? loadRegistry().limits.link_href_max_chars);
  if (cleaned.length > maxLen) {
    throw new ComponentValidationError(
      `Field '${fieldPath}' exceeds the maximum length of ${maxLen} characters.`,
    );
  }
  if (!isSafeLinkHref(cleaned)) {
    throw new ComponentValidationError(
      `Field '${fieldPath}' must be a safe http, https, mailto, or relative link.`,
    );
  }
  return cleaned;
}

function validateImageSrcField(value, spec, { fieldPath }) {
  if (typeof value !== "string") {
    throw new ComponentValidationError(
      `Field '${fieldPath}' must be a base64 raster data:image/ URL.`,
    );
  }
  const cleaned = stripAsciiWhitespace(value);
  const maxLen = Number(spec.max_length ?? loadRegistry().limits.image_src_max_chars);
  if (cleaned.length > maxLen) {
    throw new ComponentValidationError(
      `Field '${fieldPath}' exceeds the maximum image size of ${maxLen} characters.`,
    );
  }
  if (!isSafeImageSrc(cleaned, { allowBlob: false })) {
    throw new ComponentValidationError(
      `Field '${fieldPath}' must be a base64 raster data:image/ URL ` +
        `(png, jpeg, gif, or webp). External, relative, and SVG image sources are not allowed.`,
    );
  }
  return cleaned;
}

function validateListField(value, spec, { fieldPath, rootNormalized }) {
  if (!Array.isArray(value)) {
    throw new ComponentValidationError(`Field '${fieldPath}' must be a list.`);
  }
  const matchOf = spec.match_length_of;
  if (matchOf && Object.prototype.hasOwnProperty.call(rootNormalized, matchOf)) {
    const expectedLen = rootNormalized[matchOf].length;
    if (value.length !== expectedLen) {
      throw new ComponentValidationError(
        `Field '${fieldPath}' must have ${expectedLen} value(s) to match '${matchOf}'.`,
      );
    }
  }
  const minItems = Number(spec.min_items ?? 0);
  const maxItems = Number(spec.max_items ?? 100);
  if (value.length < minItems) {
    throw new ComponentValidationError(
      `Field '${fieldPath}' needs at least ${minItems} item(s).`,
    );
  }
  if (value.length > maxItems) {
    throw new ComponentValidationError(
      `Field '${fieldPath}' allows at most ${maxItems} items.`,
    );
  }
  const itemType = spec.item_type;
  if (itemType === "string") {
    const itemMin = Number(spec.item_min_length ?? 0);
    const itemMax = Number(spec.item_max_length ?? 400);
    return value.map((item, idx) =>
      validateStringField(item, {
        fieldPath: `${fieldPath}[${idx}]`,
        minLength: itemMin,
        maxLength: itemMax,
      }),
    );
  }
  if (itemType === "object") {
    return value.map((item, idx) =>
      validateObjectFields(item, spec.item_fields, {
        contextPath: `${fieldPath}[${idx}]`,
        rootNormalized,
      }),
    );
  }
  throw new ComponentValidationError(`Unsupported list item type '${itemType}'.`);
}

function validateFieldValue(value, spec, { fieldPath, rootNormalized }) {
  const fieldType = spec.type;
  if (fieldType === "string") {
    return validateStringField(value, {
      fieldPath,
      minLength: Number(spec.min_length ?? 0),
      maxLength: Number(spec.max_length ?? 4000),
    });
  }
  if (fieldType === "enum") {
    return validateEnumField(value, { fieldPath, allowed: [...spec.values] });
  }
  if (fieldType === "boolean") {
    return validateBooleanField(value, { fieldPath });
  }
  if (fieldType === "integer") {
    return validateIntegerField(value, {
      fieldPath,
      minVal: spec.min ?? null,
      maxVal: spec.max ?? null,
    });
  }
  if (fieldType === "link_url") {
    return validateLinkUrlField(value, spec, { fieldPath });
  }
  if (fieldType === "image_src") {
    return validateImageSrcField(value, spec, { fieldPath });
  }
  if (fieldType === "list") {
    return validateListField(value, spec, { fieldPath, rootNormalized });
  }
  throw new ComponentValidationError(`Unsupported field type '${fieldType}'.`);
}

function resolveMissingField(fieldName, fieldSpec, { contextPath }) {
  if (fieldSpec.required) {
    throw new ComponentValidationError(
      `Missing required field '${fieldName}' in ${contextPath}.`,
    );
  }
  if (Object.prototype.hasOwnProperty.call(fieldSpec, "default")) {
    return [true, fieldSpec.default];
  }
  return [false, null];
}

function validateObjectFields(raw, fieldsSchema, { contextPath, rootNormalized = null }) {
  if (!isPlainObject(raw)) {
    throw new ComponentValidationError(`${contextPath} must be a key-value mapping.`);
  }
  const unknown = Object.keys(raw).filter(
    key => !Object.prototype.hasOwnProperty.call(fieldsSchema, key),
  );
  if (unknown.length > 0) {
    const allowed = Object.keys(fieldsSchema).join(", ");
    throw new ComponentValidationError(
      `Unknown field(s) in ${contextPath}: ${unknown.join(", ")}. Allowed fields: ${allowed}.`,
    );
  }

  const normalized = {};
  const effectiveRoot = rootNormalized === null ? normalized : rootNormalized;
  for (const [fieldName, fieldSpec] of Object.entries(fieldsSchema)) {
    const hasOwn = Object.prototype.hasOwnProperty.call(raw, fieldName);
    const rawVal = hasOwn ? raw[fieldName] : undefined;
    if (!hasOwn || rawVal === null || rawVal === undefined) {
      const [hasDefault, defaultVal] = resolveMissingField(fieldName, fieldSpec, {
        contextPath,
      });
      if (hasDefault) {
        normalized[fieldName] = defaultVal;
      }
      continue;
    }
    normalized[fieldName] = validateFieldValue(rawVal, fieldSpec, {
      fieldPath: `${contextPath}.${fieldName}`,
      rootNormalized: effectiveRoot,
    });
  }
  return normalized;
}

/**
 * Validate and normalize `data` for visual-language component `kind`.
 */
export function validateComponent(kind, data) {
  const registry = loadRegistry();
  const components = registry.components;
  if (typeof kind !== "string" || !Object.prototype.hasOwnProperty.call(components, kind)) {
    const allowed = Object.keys(components).sort().join(", ");
    throw new ComponentValidationError(
      `Unknown component '${kind}'. Choose one of: ${allowed}.`,
    );
  }
  return validateObjectFields(data, components[kind].fields, { contextPath: kind });
}

/**
 * Parse a fenced `ua-<kind>` YAML body under the pinned subset and validate it.
 */
export function parseComponentYaml(kind, rawYaml) {
  const registry = loadRegistry();
  const components = registry.components;
  if (typeof kind !== "string" || !Object.prototype.hasOwnProperty.call(components, kind)) {
    const allowed = Object.keys(components).sort().join(", ");
    throw new ComponentValidationError(
      `Unknown component '${kind}'. Choose one of: ${allowed}.`,
    );
  }
  const limits = registry.limits;
  let parsed;
  try {
    parsed = parseYamlSubset(rawYaml, {
      maxBytes: Number(limits.component_max_bytes),
      maxDepth: Number(limits.yaml_max_depth),
      maxNodes: Number(limits.yaml_max_nodes),
      requireMapping: true,
      allowLeadingBom: true,
    });
  } catch (err) {
    if (err instanceof YamlSubsetError) {
      throw new ComponentValidationError(`Invalid ${kind} block: ${err.message}`);
    }
    throw err;
  }
  return validateComponent(kind, parsed);
}

// ---------------------------------------------------------------------------
// Component HTML renderers (byte-for-byte parity with visual_language/components.py)
// ---------------------------------------------------------------------------

const CALLOUT_TONE_LABELS = Object.freeze({
  note: "Note",
  info: "Info",
  tip: "Tip",
  warning: "Warning",
  caution: "Caution",
});

function renderCallout(data) {
  const toneRaw = String(data.tone);
  const tone = escapeHtml(toneRaw);
  const toneLabel = escapeHtml(
    CALLOUT_TONE_LABELS[toneRaw] ||
      (toneRaw ? toneRaw[0].toUpperCase() + toneRaw.slice(1) : "Note"),
  );
  const titleHtml = data.title
    ? `<p data-vl-part="title"><span data-vl-part="tone">${toneLabel}: </span><strong>${escapeHtml(data.title)}</strong></p>`
    : `<p data-vl-part="title"><span data-vl-part="tone">${toneLabel}</span></p>`;
  const bodyHtml = `<p data-vl-part="body">${escapeHtml(data.body)}</p>`;
  return `<aside data-vl-component="callout" data-vl-tone="${tone}" role="note">${titleHtml}${bodyHtml}</aside>`;
}

function renderInfobox(data) {
  const rowsHtml = data.rows
    .map(row => {
      const status = row.status;
      const statusAttr = status ? ` data-vl-status="${escapeHtml(status)}"` : "";
      const statusHtml = status
        ? ` <span data-vl-part="status">${escapeHtml(INFOBOX_STATUS_LABELS[status] || status)}</span>`
        : "";
      return (
        `<dt data-vl-part="label">${escapeHtml(row.label)}</dt>` +
        `<dd data-vl-part="value"${statusAttr}>${escapeHtml(row.value)}${statusHtml}</dd>`
      );
    })
    .join("");
  return (
    `<aside data-vl-component="infobox">` +
    `<p data-vl-part="title">${escapeHtml(data.title)}</p>` +
    `<dl data-vl-part="rows">${rowsHtml}</dl>` +
    `</aside>`
  );
}

function renderFigure(data, { offline = false } = {}) {
  const alt = escapeHtml(data.alt);
  const captionHtml = data.caption
    ? `<figcaption data-vl-part="caption">${escapeHtml(data.caption)}</figcaption>`
    : "";
  if (offline) {
    return (
      `<figure data-vl-component="figure" data-vl-offline="true">` +
      `<p data-vl-part="placeholder">Image: ${alt}</p>` +
      `${captionHtml}` +
      `</figure>`
    );
  }
  const src = escapeHtml(data.src);
  return (
    `<figure data-vl-component="figure">` +
    `<img src="${src}" alt="${alt}" data-vl-part="image">` +
    `${captionHtml}` +
    `</figure>`
  );
}

function renderPullquote(data) {
  const footerParts = [];
  if (data.attribution) {
    footerParts.push(`<strong data-vl-part="author">${escapeHtml(data.attribution)}</strong>`);
  }
  if (data.role) {
    footerParts.push(`<span data-vl-part="role">${escapeHtml(data.role)}</span>`);
  }
  const footerHtml = footerParts.length
    ? `<footer data-vl-part="attribution">${footerParts.join("")}</footer>`
    : "";
  return (
    `<blockquote data-vl-component="pullquote">` +
    `<p data-vl-part="quote">${escapeHtml(data.quote)}</p>` +
    `${footerHtml}` +
    `</blockquote>`
  );
}

function renderStats(data) {
  const colsAttr = data.columns ? ` data-vl-cols="${data.columns}"` : "";
  const itemsHtml = data.items
    .map(item => {
      const trendAttr = item.trend ? ` data-vl-trend="${escapeHtml(item.trend)}"` : "";
      const detailHtml = item.detail
        ? `<span data-vl-part="detail">${escapeHtml(item.detail)}</span>`
        : "";
      return (
        `<div data-vl-part="item"${trendAttr}>` +
        `<span data-vl-part="label">${escapeHtml(item.label)}</span>` +
        `<strong data-vl-part="value">${escapeHtml(item.value)}</strong>` +
        `${detailHtml}` +
        `</div>`
      );
    })
    .join("");
  return `<div data-vl-component="stats"${colsAttr}>${itemsHtml}</div>`;
}

function renderCards(data) {
  const colsAttr = data.columns ? ` data-vl-cols="${data.columns}"` : "";
  const itemsHtml = data.items
    .map(item => {
      const eyebrowHtml = item.eyebrow
        ? `<span data-vl-part="eyebrow">${escapeHtml(item.eyebrow)}</span>`
        : "";
      let linkHtml = "";
      if (item.href) {
        const relAttr = isExternalHttpHref(item.href) ? ' rel="noopener noreferrer"' : "";
        const label = item.link_label || item.href;
        linkHtml =
          `<p data-vl-part="link">` +
          `<a href="${escapeHtml(item.href)}"${relAttr}>${escapeHtml(label)}</a>` +
          `</p>`;
      }
      return (
        `<section data-vl-part="card">` +
        `${eyebrowHtml}` +
        `<p data-vl-part="title">${escapeHtml(item.title)}</p>` +
        `<p data-vl-part="body">${escapeHtml(item.body)}</p>` +
        `${linkHtml}` +
        `</section>`
      );
    })
    .join("");
  return `<div data-vl-component="cards"${colsAttr}>${itemsHtml}</div>`;
}

function renderSteps(data) {
  const titleHtml = data.title
    ? `<p data-vl-part="title">${escapeHtml(data.title)}</p>`
    : "";
  const itemsHtml = data.items
    .map(item => {
      const detailHtml = item.detail
        ? `<p data-vl-part="step-detail">${escapeHtml(item.detail)}</p>`
        : "";
      return (
        `<li data-vl-part="step">` +
        `<strong data-vl-part="step-title">${escapeHtml(item.title)}</strong>` +
        `<p data-vl-part="step-body">${escapeHtml(item.body)}</p>` +
        `${detailHtml}` +
        `</li>`
      );
    })
    .join("");
  return `<section data-vl-component="steps">${titleHtml}<ol data-vl-part="list">${itemsHtml}</ol></section>`;
}

function renderTimeline(data) {
  const titleHtml = data.title
    ? `<p data-vl-part="title">${escapeHtml(data.title)}</p>`
    : "";
  const itemsHtml = data.items
    .map(item => {
      const status = item.status;
      const statusAttr = status ? ` data-vl-status="${escapeHtml(status)}"` : "";
      const statusHtml = status
        ? ` <span data-vl-part="status">${escapeHtml(TIMELINE_STATUS_LABELS[status] || status)}</span>`
        : "";
      const bodyHtml = item.body
        ? `<p data-vl-part="entry-body">${escapeHtml(item.body)}</p>`
        : "";
      return (
        `<li data-vl-part="entry"${statusAttr}>` +
        `<time data-vl-part="date">${escapeHtml(item.date)}</time>${statusHtml}` +
        `<strong data-vl-part="entry-title">${escapeHtml(item.title)}</strong>` +
        `${bodyHtml}` +
        `</li>`
      );
    })
    .join("");
  return `<section data-vl-component="timeline">${titleHtml}<ol data-vl-part="list">${itemsHtml}</ol></section>`;
}

function renderComparison(data) {
  const captionHtml = data.caption
    ? `<caption data-vl-part="caption">${escapeHtml(data.caption)}</caption>`
    : "";
  const colThs = data.columns
    .map(col => `<th scope="col" data-vl-part="column">${escapeHtml(col)}</th>`)
    .join("");
  const rowsHtml = data.rows
    .map(row => {
      const cells = row.values
        .map(cell => `<td data-vl-part="cell">${escapeHtml(cell)}</td>`)
        .join("");
      return `<tr><th scope="row" data-vl-part="row-label">${escapeHtml(row.label)}</th>${cells}</tr>`;
    })
    .join("");
  return (
    `<div data-vl-component="comparison">` +
    `<table data-vl-part="table">${captionHtml}` +
    `<thead><tr><td data-vl-part="corner"></td>${colThs}</tr></thead>` +
    `<tbody>${rowsHtml}</tbody>` +
    `</table>` +
    `</div>`
  );
}

function renderChecklist(data) {
  const titleHtml = data.title
    ? `<p data-vl-part="title">${escapeHtml(data.title)}</p>`
    : "";
  const itemsHtml = data.items
    .map(item => {
      const checked = Boolean(item.checked);
      const checkedStr = checked ? "true" : "false";
      const mark = checked ? "✓" : "☐";
      const stateLabel = checked ? "Done: " : "Not done: ";
      const noteHtml = item.note
        ? `<span data-vl-part="note"><span data-vl-part="note-sep"> — </span>${escapeHtml(item.note)}</span>`
        : "";
      return (
        `<li data-vl-part="item" data-vl-checked="${checkedStr}">` +
        `<span data-vl-part="box">` +
        `<span data-vl-part="mark" aria-hidden="true">${mark}</span>` +
        `<span data-vl-part="state">${stateLabel}</span>` +
        `</span>` +
        ` <span data-vl-part="text">${escapeHtml(item.text)}</span>` +
        `${noteHtml}` +
        `</li>`
      );
    })
    .join("");
  return `<section data-vl-component="checklist">${titleHtml}<ul data-vl-part="list">${itemsHtml}</ul></section>`;
}

const COMPONENT_RENDERERS = {
  callout: renderCallout,
  infobox: renderInfobox,
  figure: renderFigure,
  pullquote: renderPullquote,
  stats: renderStats,
  cards: renderCards,
  steps: renderSteps,
  timeline: renderTimeline,
  comparison: renderComparison,
  checklist: renderChecklist,
};

/**
 * Validate `data` and render semantic, escaped HTML for component `kind`.
 */
export function renderComponentHtml(kind, data, { offline = false } = {}) {
  const normalized = validateComponent(kind, data);
  const renderer = COMPONENT_RENDERERS[kind];
  if (!renderer) {
    throw new ComponentValidationError(`Unsupported component '${kind}'.`);
  }
  return renderer(normalized, { offline });
}
