/**
 * Narrow YAML front-matter parsing, design validation, lenient reader
 * resolution, and byte-preserving Design-panel rewriting mirroring
 * `visual_language/design.py`.
 */

import { loadRegistry } from "./registry.mjs";
import {
  YamlSubsetError,
  parseYamlMappingOrNone,
  parseYamlSubset,
  stripAsciiWhitespace,
  utf8ByteLength,
} from "./yamlSubset.mjs";

const DELIM_RE = /^---[ \t]*$/;
const TOP_DESIGN_KEY_RE = /^(?:design|"design"|'design')[ \t]*:(.*)$/;

export const UNSAFE_REWRITE_MESSAGE =
  "This page's front matter is written in a form the Design panel cannot change safely. " +
  "Edit the design: lines in the Markdown source.";

export class DesignValidationError extends Error {
  constructor(message) {
    super(message);
    this.name = "DesignValidationError";
  }
}

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function splitLinesKeepends(text) {
  if (!text) return [];
  const lines = [];
  let start = 0;
  const len = text.length;
  let idx = 0;
  while (idx < len) {
    const ch = text[idx];
    if (ch === "\r") {
      const step = idx + 1 < len && text[idx + 1] === "\n" ? 2 : 1;
      lines.push(text.slice(start, idx + step));
      idx += step;
      start = idx;
    } else if (ch === "\n") {
      lines.push(text.slice(start, idx + 1));
      idx += 1;
      start = idx;
    } else {
      idx += 1;
    }
  }
  if (start < len) {
    lines.push(text.slice(start));
  }
  return lines;
}

function stripLineEnding(line) {
  if (line.endsWith("\r\n")) return line.slice(0, -2);
  if (line.endsWith("\n") || line.endsWith("\r")) return line.slice(0, -1);
  return line;
}

function lineEndingOf(line) {
  if (line.endsWith("\r\n")) return "\r\n";
  if (line.endsWith("\n")) return "\n";
  if (line.endsWith("\r")) return "\r";
  return "";
}

function stripLeadingBlankLine(body) {
  if (body.startsWith("\r\n")) return body.slice(2);
  if (body.startsWith("\n")) return body.slice(1);
  return body;
}

function findClosingDelimiterIndex(lines, { maxLines, maxBytes }) {
  let blockBytes = 0;
  for (let idx = 1; idx < lines.length; idx += 1) {
    const line = lines[idx];
    if (DELIM_RE.test(stripLineEnding(line))) {
      return idx;
    }
    if (idx - 1 >= maxLines) {
      return null;
    }
    blockBytes += utf8ByteLength(line);
    if (blockBytes > maxBytes) {
      return null;
    }
  }
  return null;
}

export function splitLeadingFrontMatterRaw(text) {
  if (typeof text !== "string" || !text) return null;
  const bom = text.startsWith("\ufeff") ? "\ufeff" : "";
  const withoutBom = bom ? text.slice(1) : text;
  const lines = splitLinesKeepends(withoutBom);
  if (lines.length < 2) return null;

  const firstLine = lines[0];
  const firstEnding = lineEndingOf(firstLine);
  if (!firstEnding || !DELIM_RE.test(stripLineEnding(firstLine))) {
    return null;
  }

  const limits = loadRegistry().limits;
  const closeIdx = findClosingDelimiterIndex(lines, {
    maxLines: Number(limits.front_matter_max_lines),
    maxBytes: Number(limits.front_matter_max_bytes),
  });
  if (closeIdx === null) return null;

  return {
    bom,
    newline: firstEnding === "\r\n" ? "\r\n" : "\n",
    openLine: firstLine,
    rawBlock: lines.slice(1, closeIdx).join(""),
    closeLine: lines[closeIdx],
    body: lines.slice(closeIdx + 1).join(""),
  };
}

function leadingIndent(line) {
  let count = 0;
  for (const ch of line) {
    if (ch === " " || ch === "\t") {
      count += 1;
    } else {
      break;
    }
  }
  return count;
}

function escapeRegexLiteral(text) {
  return String(text).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function rawBlockMentionsTopLevelKey(rawBlock, key) {
  const escaped = escapeRegexLiteral(key);
  const topOrExplicitRe = new RegExp(
    `^(?:(?:${escaped}|"${escaped}"|'${escaped}')[ \\t]*:|\\?[ \\t]+(?:${escaped}|"${escaped}"|'${escaped}')(?:[ \\t]*(?:#.*)?$))`,
  );
  const flowKeyRe = new RegExp(`(?:^|[{,])[ \\t]*(?:${escaped}|"${escaped}"|'${escaped}')[ \\t]*:`);
  const meaningful = [];
  for (const rawLine of splitLinesKeepends(rawBlock)) {
    const plain = stripLineEnding(rawLine);
    const trimmed = stripAsciiWhitespace(plain);
    if (!trimmed || trimmed.startsWith("#")) continue;
    meaningful.push(plain);
  }
  if (meaningful.length === 0) return false;
  const firstTrimmed = stripAsciiWhitespace(meaningful[0]);
  if (firstTrimmed.startsWith("{")) {
    return flowKeyRe.test(meaningful.join(" "));
  }
  const minIndent = Math.min(...meaningful.map(leadingIndent));
  for (const line of meaningful) {
    if (leadingIndent(line) !== minIndent) continue;
    const candidate = line.slice(minIndent).replace(/^\ufeff+/, "");
    if (topOrExplicitRe.test(candidate)) {
      return true;
    }
  }
  return false;
}

function rawBlockMentionsDesignKey(rawBlock) {
  return rawBlockMentionsTopLevelKey(rawBlock, "design");
}

export function formatDesignYamlLines(design) {
  return [
    "design:",
    `  style: ${design.style}`,
    `  accent: ${design.accent}`,
    `  cover: ${design.cover}`,
    `  type: ${design.type}`,
    `  layout: ${design.layout}`,
  ];
}

export function formatDesignYaml(design) {
  return `---\n${formatDesignYamlLines(design).join("\n")}\n---`;
}

/**
 * Parse leading YAML front matter into absent, valid, or unreadable states.
 */
export function parseFrontMatter(text) {
  const source = text == null ? "" : String(text);
  const bom = source.startsWith("\ufeff") ? "\ufeff" : "";
  const newline = source.includes("\r\n") ? "\r\n" : "\n";
  const raw = splitLeadingFrontMatterRaw(source);
  if (raw === null) {
    return {
      hasFrontMatter: false,
      rawFrontMatter: "",
      data: {},
      body: source,
      bom,
      newline,
      unreadableReason: null,
    };
  }

  const limits = loadRegistry().limits;
  let isMapping = false;
  let parsed = null;
  try {
    [isMapping, parsed] = parseYamlMappingOrNone(raw.rawBlock, {
      maxBytes: Number(limits.front_matter_max_bytes),
      maxDepth: Number(limits.yaml_max_depth),
      maxNodes: Number(limits.yaml_max_nodes),
      allowLeadingBom: false,
    });
  } catch (err) {
    if (err instanceof YamlSubsetError) {
      return {
        hasFrontMatter: true,
        rawFrontMatter: raw.rawBlock,
        data: {},
        body: raw.body,
        bom: raw.bom,
        newline: raw.newline,
        unreadableReason: err.message,
      };
    }
    throw err;
  }

  if (!isMapping || parsed === null) {
    return {
      hasFrontMatter: false,
      rawFrontMatter: "",
      data: {},
      body: source,
      bom,
      newline,
      unreadableReason: null,
    };
  }

  return {
    hasFrontMatter: true,
    rawFrontMatter: raw.rawBlock,
    data: parsed,
    body: raw.body,
    bom: raw.bom,
    newline: raw.newline,
    unreadableReason: null,
  };
}

/**
 * Return `text` without a leading front-matter block (readable or unreadable).
 */
export function stripFrontMatter(text) {
  const parsed = parseFrontMatter(text);
  if (!parsed.hasFrontMatter) return parsed.body;
  return stripLeadingBlankLine(parsed.body);
}

function formatChoices(names) {
  return [...names].map(String).sort().join(", ");
}

function validateDesignMapping(rawDesign, { contextLabel = "Page" } = {}) {
  const registry = loadRegistry();
  if (!isPlainObject(rawDesign)) {
    throw new DesignValidationError(
      `${contextLabel} 'design' must be a mapping with keys: ${registry.design_keys.join(", ")}.`,
    );
  }

  const allowedKeys = registry.design_keys;
  const allowedSet = new Set(allowedKeys);
  const unknown = Object.keys(rawDesign).filter(key => !allowedSet.has(key));
  if (unknown.length > 0) {
    throw new DesignValidationError(
      `Unknown ${contextLabel.toLowerCase()} design field(s): ${unknown.join(", ")}. ` +
        `Allowed fields: ${allowedKeys.join(", ")}.`,
    );
  }

  const { styles, accents, covers, types, layouts } = registry;

  function expectChoice(field, allowed, fallback) {
    if (!Object.prototype.hasOwnProperty.call(rawDesign, field)) {
      return fallback;
    }
    const value = rawDesign[field];
    if (typeof value !== "string" || !stripAsciiWhitespace(value)) {
      throw new DesignValidationError(
        `${contextLabel} design '${field}' must be a non-empty name. ` +
          `Choose one of: ${formatChoices(Object.keys(allowed))}.`,
      );
    }
    const cleaned = stripAsciiWhitespace(value);
    if (!Object.prototype.hasOwnProperty.call(allowed, cleaned)) {
      throw new DesignValidationError(
        `Unknown ${contextLabel.toLowerCase()} design ${field} '${cleaned}'. ` +
          `Choose one of: ${formatChoices(Object.keys(allowed))}.`,
      );
    }
    return cleaned;
  }

  const style = expectChoice("style", styles, String(registry.default_style));
  const defaults = styles[style];
  return {
    style,
    accent: expectChoice("accent", accents, String(defaults.accent)),
    cover: expectChoice("cover", covers, String(defaults.cover)),
    type: expectChoice("type", types, String(defaults.type)),
    layout: expectChoice("layout", layouts, String(defaults.layout)),
  };
}

function refuseUnparsedDesignBlock(body) {
  const raw = splitLeadingFrontMatterRaw(body == null ? "" : String(body));
  if (raw === null || !rawBlockMentionsDesignKey(raw.rawBlock)) {
    return;
  }
  const limits = loadRegistry().limits;
  try {
    parseYamlSubset(raw.rawBlock, {
      maxBytes: Number(limits.front_matter_max_bytes),
      maxDepth: Number(limits.yaml_max_depth),
      maxNodes: Number(limits.yaml_max_nodes),
      requireMapping: true,
      allowLeadingBom: false,
    });
  } catch (err) {
    if (err instanceof YamlSubsetError) {
      throw new DesignValidationError(`Invalid page front matter: ${err.message}`);
    }
    throw err;
  }
}

/**
 * Validate optional `design:` front matter on a knowledge page write.
 */
export function validatePageDesign(body) {
  const parsed = parseFrontMatter(body);
  if (!parsed.hasFrontMatter) {
    refuseUnparsedDesignBlock(body);
    return null;
  }
  if (parsed.unreadableReason !== null) {
    if (rawBlockMentionsDesignKey(parsed.rawFrontMatter)) {
      throw new DesignValidationError(`Invalid page front matter: ${parsed.unreadableReason}`);
    }
    return null;
  }
  if (!Object.prototype.hasOwnProperty.call(parsed.data, "design")) {
    return null;
  }
  return validateDesignMapping(parsed.data.design, { contextLabel: "Page" });
}

/**
 * Resolve a page's `design:` block for reading, ignoring unknown values (A2).
 */
export function resolvePageDesignLenient(body) {
  const parsed = parseFrontMatter(body);
  if (
    !parsed.hasFrontMatter ||
    parsed.unreadableReason !== null ||
    !Object.prototype.hasOwnProperty.call(parsed.data, "design")
  ) {
    return null;
  }
  const rawDesign = parsed.data.design;
  if (!isPlainObject(rawDesign)) {
    return null;
  }

  const registry = loadRegistry();
  const { styles, accents, covers, types, layouts } = registry;

  const rawStyle = rawDesign.style;
  const cleanedStyle = typeof rawStyle === "string" ? stripAsciiWhitespace(rawStyle) : "";
  const style = Object.prototype.hasOwnProperty.call(styles, cleanedStyle)
    ? cleanedStyle
    : String(registry.default_style);
  const defaults = styles[style];

  function pick(field, allowed, fallback) {
    const val = rawDesign[field];
    if (typeof val === "string") {
      const cleaned = stripAsciiWhitespace(val);
      if (Object.prototype.hasOwnProperty.call(allowed, cleaned)) {
        return cleaned;
      }
    }
    return fallback;
  }

  return {
    style,
    accent: pick("accent", accents, String(defaults.accent)),
    cover: pick("cover", covers, String(defaults.cover)),
    type: pick("type", types, String(defaults.type)),
    layout: pick("layout", layouts, String(defaults.layout)),
  };
}

// ---------------------------------------------------------------------------
// Byte-preserving Design panel front-matter rewrite (C08, C16, C25)
// ---------------------------------------------------------------------------

function stepFlowChar(ch, state) {
  const [braceDepth, inSingle, inDouble, escaped] = state;
  if (escaped) return [false, [braceDepth, inSingle, inDouble, false]];
  if (inDouble) return [false, [braceDepth, false, ch !== '"', ch === "\\"]];
  if (inSingle) return [false, [braceDepth, ch !== "'", false, false]];
  if (ch === "#") return [true, state];
  if (ch === '"') return [false, [braceDepth, false, true, false]];
  if (ch === "'") return [false, [braceDepth, true, false, false]];
  const delta = ch === "{" ? 1 : ch === "}" ? -1 : 0;
  return [false, [braceDepth + delta, false, false, false]];
}

function scanFlowLineBraces(scanLine, startCol, braceDepth, inSingle, inDouble) {
  let state = [braceDepth, inSingle, inDouble, false];
  for (let i = startCol; i < scanLine.length; i += 1) {
    const [stop, next] = stepFlowChar(scanLine[i], state);
    state = next;
    if (stop) break;
  }
  return [state[0], state[1], state[2]];
}

function scanFlowMappingEnd(lines, startIdx) {
  let braceDepth = 0;
  let inSingle = false;
  let inDouble = false;
  let scanIdx = startIdx;
  while (scanIdx < lines.length) {
    const scanLine = stripLineEnding(lines[scanIdx]);
    const startCol = scanIdx === startIdx ? scanLine.indexOf(":") + 1 : 0;
    [braceDepth, inSingle, inDouble] = scanFlowLineBraces(
      scanLine,
      startCol,
      braceDepth,
      inSingle,
      inDouble,
    );
    scanIdx += 1;
    if (braceDepth <= 0) break;
  }
  return scanIdx;
}

function scanIndentedBlockEnd(lines, startIdx) {
  let lastIndented = startIdx;
  for (let scanIdx = startIdx + 1; scanIdx < lines.length; scanIdx += 1) {
    const candidate = stripLineEnding(lines[scanIdx]);
    if (!stripAsciiWhitespace(candidate)) continue;
    if (candidate[0] === " " || candidate[0] === "\t") {
      lastIndented = scanIdx;
      continue;
    }
    break;
  }
  return lastIndented + 1;
}

function findTopLevelDesignSpan(lines) {
  for (let idx = 0; idx < lines.length; idx += 1) {
    const plain = stripLineEnding(lines[idx]);
    if (!plain || plain[0] === " " || plain[0] === "\t" || plain[0] === "#" || plain[0] === "-") {
      continue;
    }
    const match = TOP_DESIGN_KEY_RE.exec(plain);
    if (!match) continue;
    const rest = stripAsciiWhitespace(match[1]);
    const restNoComment =
      rest.startsWith('"') || rest.startsWith("'")
        ? rest
        : stripAsciiWhitespace(rest.split("#", 1)[0]);
    if (restNoComment.startsWith("{")) {
      return [idx, scanFlowMappingEnd(lines, idx)];
    }
    if (
      restNoComment &&
      !["|", "|-", "|+", ">", ">-", ">+"].includes(restNoComment)
    ) {
      return [idx, idx + 1];
    }
    return [idx, scanIndentedBlockEnd(lines, idx)];
  }
  return null;
}

function prependDesignBlock(source, design) {
  const bom = source.startsWith("\ufeff") ? "\ufeff" : "";
  const withoutBom = bom ? source.slice(1) : source;
  const nl = withoutBom.includes("\r\n") ? "\r\n" : "\n";
  const block = ["---", ...formatDesignYamlLines(design), "---"].join(nl);
  if (!withoutBom) {
    return [`${bom}${block}${nl}`, ""];
  }
  if (withoutBom.startsWith("\r\n") || withoutBom.startsWith("\n")) {
    return [`${bom}${block}${nl}${withoutBom}`, withoutBom];
  }
  return [`${bom}${block}${nl}${nl}${withoutBom}`, `${nl}${withoutBom}`];
}

function deepEqual(a, b) {
  if (a === b) return true;
  if (typeof a !== typeof b || a === null || b === null) return false;
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    return a.every((item, idx) => deepEqual(item, b[idx]));
  }
  if (typeof a === "object") {
    const aKeys = Object.keys(a);
    const bKeys = Object.keys(b);
    if (aKeys.length !== bKeys.length) return false;
    return aKeys.every(
      key => Object.prototype.hasOwnProperty.call(b, key) && deepEqual(a[key], b[key]),
    );
  }
  return false;
}

function omitDesignKey(data) {
  const copy = {};
  for (const [key, value] of Object.entries(data)) {
    if (key !== "design") copy[key] = value;
  }
  return copy;
}

function verifyRewrittenFrontMatter({ original, candidate, expectedDesign, expectedBody }) {
  const otherKeys = omitDesignKey(original.data);
  const after = parseFrontMatter(candidate);

  if (expectedDesign === null) {
    if (Object.keys(otherKeys).length === 0) {
      if (after.hasFrontMatter || after.body !== expectedBody) {
        throw new DesignValidationError(UNSAFE_REWRITE_MESSAGE);
      }
      return;
    }
    if (
      !after.hasFrontMatter ||
      after.unreadableReason !== null ||
      Object.prototype.hasOwnProperty.call(after.data, "design") ||
      !deepEqual(after.data, otherKeys) ||
      after.body !== expectedBody
    ) {
      throw new DesignValidationError(UNSAFE_REWRITE_MESSAGE);
    }
    return;
  }

  if (!after.hasFrontMatter || after.unreadableReason !== null) {
    throw new DesignValidationError(UNSAFE_REWRITE_MESSAGE);
  }
  const afterOther = omitDesignKey(after.data);
  if (!deepEqual(afterOther, otherKeys) || after.body !== expectedBody) {
    throw new DesignValidationError(UNSAFE_REWRITE_MESSAGE);
  }
  if (!deepEqual(after.data.design, expectedDesign)) {
    throw new DesignValidationError(UNSAFE_REWRITE_MESSAGE);
  }
}

function buildUpdatedFrontMatterLines(rawLines, replacementLines, { nl, hadDesignKey }) {
  const span = findTopLevelDesignSpan(rawLines);
  if (span !== null) {
    const [startIdx, endIdx] = span;
    return [...rawLines.slice(0, startIdx), ...replacementLines, ...rawLines.slice(endIdx)];
  }
  if (replacementLines.length === 0) {
    if (hadDesignKey) {
      throw new DesignValidationError(UNSAFE_REWRITE_MESSAGE);
    }
    return null;
  }
  const updated = [...rawLines];
  if (updated.length > 0 && !lineEndingOf(updated[updated.length - 1])) {
    updated[updated.length - 1] = `${updated[updated.length - 1]}${nl}`;
  }
  updated.push(...replacementLines);
  return updated;
}

function checkFrontMatterBounds(lines) {
  const limits = loadRegistry().limits;
  const maxLines = Number(limits.front_matter_max_lines);
  const maxBytes = Number(limits.front_matter_max_bytes);
  if (lines.length > maxLines || utf8ByteLength(lines.join("")) > maxBytes) {
    const kb = Math.floor(maxBytes / 1024);
    throw new DesignValidationError(
      `This page's front matter is too long to add a design ` +
        `(limit ${maxLines} lines, ${kb} KB). Shorten the front matter first.`,
    );
  }
}

/**
 * Rewrite or insert only the `design:` block in page front matter.
 *
 * Preserves BOM, CRLF/LF line endings, comments, and unrelated keys byte for
 * byte (C08). Checks front-matter size bounds before building (C25) and
 * re-parses the result before returning (C16).
 */
export function rewriteDesignFrontMatter(text, design) {
  const source = text == null ? "" : String(text);
  const normalizedDesign =
    design == null ? null : validateDesignMapping(design, { contextLabel: "Page" });
  const parsed = parseFrontMatter(source);
  if (parsed.unreadableReason !== null) {
    throw new DesignValidationError(UNSAFE_REWRITE_MESSAGE);
  }

  const raw = parsed.hasFrontMatter ? splitLeadingFrontMatterRaw(source) : null;
  if (raw === null) {
    const rawUnparsed = splitLeadingFrontMatterRaw(source);
    if (rawUnparsed !== null && rawBlockMentionsDesignKey(rawUnparsed.rawBlock)) {
      throw new DesignValidationError(UNSAFE_REWRITE_MESSAGE);
    }
    if (normalizedDesign === null) return source;
    const [candidate, expectedBody] = prependDesignBlock(source, normalizedDesign);
    verifyRewrittenFrontMatter({
      original: parsed,
      candidate,
      expectedDesign: normalizedDesign,
      expectedBody,
    });
    return candidate;
  }

  const nl = raw.newline;
  const replacementLines =
    normalizedDesign !== null
      ? formatDesignYamlLines(normalizedDesign).map(line => `${line}${nl}`)
      : [];
  const newLines = buildUpdatedFrontMatterLines(
    splitLinesKeepends(raw.rawBlock),
    replacementLines,
    {
      nl,
      hadDesignKey: Object.prototype.hasOwnProperty.call(parsed.data, "design"),
    },
  );
  if (newLines === null) return source;
  checkFrontMatterBounds(newLines);

  let candidate;
  let expectedBody;
  if (!newLines.some(line => stripAsciiWhitespace(stripLineEnding(line)))) {
    candidate = `${raw.bom}${stripLeadingBlankLine(raw.body)}`;
    expectedBody = candidate;
  } else {
    candidate = `${raw.bom}${raw.openLine}${newLines.join("")}${raw.closeLine}${raw.body}`;
    expectedBody = raw.body;
  }

  verifyRewrittenFrontMatter({
    original: parsed,
    candidate,
    expectedDesign: normalizedDesign,
    expectedBody,
  });
  return candidate;
}
