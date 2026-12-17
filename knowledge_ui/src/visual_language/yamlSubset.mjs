/**
 * Pinned failsafe YAML subset parser mirroring `visual_language/yaml_subset.py`.
 *
 * Every scalar is decoded strictly as a string (no YAML 1.1 implicit typing of
 * dates, sexagesimal times like `12:30`, `yes`/`no`, octal `010`, or
 * underscored integers like `1_000`). Anchors, aliases, explicit tags,
 * directives, non-string mapping keys, empty mapping keys, multiple YAML
 * documents, duplicate keys, tabs outside quoted/block scalars and comments,
 * and cross-version line-break or control characters (U+0085, U+2028, U+2029,
 * non-leading BOM, lone surrogates, and control characters other than tab/CR/LF)
 * are refused so Python and the browser parser agree identically on every input.
 */

import { isAlias, isMap, isPair, isScalar, isSeq, parseAllDocuments } from "yaml";

export const DEFAULT_MAX_BYTES = 8192;
export const DEFAULT_MAX_DEPTH = 8;
export const DEFAULT_MAX_NODES = 500;

const LEADING_ASCII_WS_RE = /^[ \t\r\n]+/;
const TRAILING_ASCII_WS_RE = /[ \t\r\n]+$/;
// Reject ASCII controls other than \t, \r, \n; C1 NEL; Unicode line/para
// separators; and UTF-16 surrogate code units (unpaired checked separately so
// valid astral emoji surrogate pairs pass while lone surrogates fail).
const DISALLOWED_NON_SURROGATE_RE = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u0085\u2028\u2029]/;

export class YamlSubsetError extends Error {
  constructor(message) {
    super(message);
    this.name = "YamlSubsetError";
  }
}

/**
 * Trim only ASCII space, tab, CR, and LF so Python and JS match identically (C18).
 */
export function stripAsciiWhitespace(value) {
  return String(value).replace(LEADING_ASCII_WS_RE, "").replace(TRAILING_ASCII_WS_RE, "");
}

/**
 * Count UTF-8 bytes identically to Python's `len(text.encode("utf-8", errors="surrogatepass"))`.
 * Lone surrogates count as 3 UTF-8 bytes (WTF-8 / CESU-8), matching Python's surrogatepass.
 */
export function utf8ByteLength(text) {
  const str = String(text);
  let bytes = 0;
  for (let i = 0; i < str.length; i += 1) {
    const code = str.charCodeAt(i);
    if (code <= 0x7f) {
      bytes += 1;
    } else if (code <= 0x7ff) {
      bytes += 2;
    } else if (code >= 0xd800 && code <= 0xdbff) {
      if (i + 1 < str.length) {
        const next = str.charCodeAt(i + 1);
        if (next >= 0xdc00 && next <= 0xdfff) {
          bytes += 4;
          i += 1;
          continue;
        }
      }
      // Unpaired high surrogate: 3 bytes under surrogatepass.
      bytes += 3;
    } else {
      // BMP >= 0x800 or unpaired low surrogate: 3 bytes.
      bytes += 3;
    }
  }
  return bytes;
}

/**
 * Return true when `text` contains any unpaired UTF-16 surrogate code unit.
 */
export function hasLoneSurrogate(text) {
  const str = String(text);
  for (let i = 0; i < str.length; i += 1) {
    const code = str.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      if (i + 1 >= str.length) return true;
      const next = str.charCodeAt(i + 1);
      if (next < 0xdc00 || next > 0xdfff) return true;
      i += 1;
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      return true;
    }
  }
  return false;
}

function validateAndNormalizeYamlSource(source, { allowLeadingBom }) {
  let text = source;
  if (allowLeadingBom && text.startsWith("\ufeff")) {
    text = text.slice(1);
  }
  if (text.includes("\ufeff")) {
    throw new YamlSubsetError("YAML block contains a misplaced byte-order mark.");
  }
  if (hasLoneSurrogate(text)) {
    throw new YamlSubsetError("YAML block contains an invalid Unicode surrogate character.");
  }
  const match = DISALLOWED_NON_SURROGATE_RE.exec(text);
  if (match !== null) {
    const code = match[0].charCodeAt(0);
    if (code === 0x0085 || code === 0x2028 || code === 0x2029) {
      throw new YamlSubsetError(
        "YAML block contains a non-standard Unicode line-break character.",
      );
    }
    throw new YamlSubsetError("YAML block contains a disallowed control character.");
  }
  if (text.includes("\r")) {
    text = text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  }
  return text;
}

/**
 * PyYAML (YAML 1.1) rejects tab characters in structural whitespace and plain
 * scalars, allowing them only inside quoted scalars, block scalars, and comments.
 * Inspect the CST tokens produced with `keepSourceTokens: true` to enforce the
 * exact same rule in JS.
 */
function findForbiddenTabOffset(token) {
  if (!token || typeof token !== "object") return null;
  if (Array.isArray(token)) {
    for (const item of token) {
      const hit = findForbiddenTabOffset(item);
      if (hit !== null) return hit;
    }
    return null;
  }
  if (token.type === "space" || token.type === "scalar") {
    const tabIdx = typeof token.source === "string" ? token.source.indexOf("\t") : -1;
    if (tabIdx !== -1) {
      return (typeof token.offset === "number" ? token.offset : 0) + tabIdx;
    }
  }
  if (
    token.type === "double-quoted-scalar" ||
    token.type === "single-quoted-scalar" ||
    token.type === "block-scalar" ||
    token.type === "comment"
  ) {
    return null;
  }
  for (const field of ["start", "key", "sep", "value", "items", "end", "props"]) {
    if (token[field]) {
      const hit = findForbiddenTabOffset(token[field]);
      if (hit !== null) return hit;
    }
  }
  return null;
}

function lineNumberAtOffset(text, offset) {
  let line = 1;
  const limit = Math.min(offset, text.length);
  for (let i = 0; i < limit; i += 1) {
    if (text.charCodeAt(i) === 10) line += 1;
  }
  return line;
}

function hasExplicitDirectives(doc) {
  const directives = doc?.directives;
  if (!directives) return false;
  if (directives.yaml?.explicit) return true;
  const tags = directives.tags || {};
  const tagKeys = Object.keys(tags);
  if (tagKeys.length !== 1 || tags["!!"] !== "tag:yaml.org,2002:") {
    return true;
  }
  if (typeof directives.toString === "function" && directives.toString().trim()) {
    return true;
  }
  return false;
}

function checkNodeForbidden(node) {
  if (!node || typeof node !== "object") return;
  if (isAlias(node) || node.anchor) {
    throw new YamlSubsetError("YAML anchors and aliases are not allowed.");
  }
  if (node.tag) {
    throw new YamlSubsetError("YAML tags are not allowed.");
  }
}

class SubsetAstWalker {
  constructor({ maxDepth, maxNodes }) {
    this.maxDepth = maxDepth;
    this.maxNodes = maxNodes;
    this.nodes = 0;
  }

  bumpNode() {
    this.nodes += 1;
    if (this.nodes > this.maxNodes) {
      throw new YamlSubsetError(`YAML block exceeds the limit of ${this.maxNodes} items.`);
    }
  }

  walkValue(node, depth) {
    if (node === null || node === undefined) {
      this.bumpNode();
      return "";
    }
    checkNodeForbidden(node);
    this.bumpNode();
    if (isScalar(node)) {
      return node.value === null || node.value === undefined ? "" : String(node.value);
    }
    if (isMap(node)) {
      if (depth >= this.maxDepth) {
        throw new YamlSubsetError(
          `YAML nesting exceeds the limit of ${this.maxDepth} levels.`,
        );
      }
      return this.walkMapping(node, depth + 1);
    }
    if (isSeq(node)) {
      if (depth >= this.maxDepth) {
        throw new YamlSubsetError(
          `YAML nesting exceeds the limit of ${this.maxDepth} levels.`,
        );
      }
      return this.walkSequence(node, depth + 1);
    }
    throw new YamlSubsetError("Unsupported YAML structure.");
  }

  walkMapping(mapNode, depth) {
    const result = Object.create(null);
    for (const item of mapNode.items) {
      if (!isPair(item)) {
        throw new YamlSubsetError("Unsupported YAML structure.");
      }
      const keyNode = item.key;
      if (keyNode === null || keyNode === undefined) {
        throw new YamlSubsetError("YAML mapping keys must not be empty.");
      }
      checkNodeForbidden(keyNode);
      if (!isScalar(keyNode)) {
        throw new YamlSubsetError("YAML mapping keys must be strings.");
      }
      this.bumpNode();
      const key =
        keyNode.value === null || keyNode.value === undefined ? "" : String(keyNode.value);
      if (!key) {
        throw new YamlSubsetError("YAML mapping keys must not be empty.");
      }
      if (Object.prototype.hasOwnProperty.call(result, key)) {
        throw new YamlSubsetError(`Duplicate YAML key '${key}' is not allowed.`);
      }
      result[key] = this.walkValue(item.value, depth);
    }
    // Convert null-prototype map to a regular plain object while keeping own keys safe.
    const plain = {};
    for (const [k, v] of Object.entries(result)) {
      Object.defineProperty(plain, k, {
        value: v,
        enumerable: true,
        writable: true,
        configurable: true,
      });
    }
    return plain;
  }

  walkSequence(seqNode, depth) {
    const items = [];
    for (const item of seqNode.items) {
      items.push(this.walkValue(item, depth));
    }
    return items;
  }
}

function formatYamlParseError(err) {
  const line = err?.linePos?.[0]?.line;
  const firstLine = String(err?.message || err || "Invalid YAML syntax").split("\n")[0];
  if (typeof line === "number" && line > 0) {
    return `Invalid YAML syntax on line ${line}: ${firstLine}`;
  }
  return `Invalid YAML syntax: ${firstLine}`;
}

function parseSingleDocument(
  source,
  {
    maxBytes,
    maxDepth,
    maxNodes,
    requireMapping,
    syntaxErrorReturnsNone,
    disallowedCharReturnsNone,
    allowLeadingBom,
  },
) {
  if (typeof source !== "string") {
    throw new YamlSubsetError("YAML input must be a string.");
  }
  if (utf8ByteLength(source) > maxBytes) {
    throw new YamlSubsetError(`YAML block exceeds the maximum size of ${maxBytes} bytes.`);
  }

  let normalized;
  try {
    normalized = validateAndNormalizeYamlSource(source, { allowLeadingBom });
  } catch (err) {
    if (err instanceof YamlSubsetError && disallowedCharReturnsNone) {
      return [false, null];
    }
    throw err;
  }

  let docs;
  try {
    docs = parseAllDocuments(normalized, {
      schema: "failsafe",
      version: "1.1",
      uniqueKeys: false,
      strict: true,
      keepSourceTokens: true,
      logLevel: "silent",
    });
  } catch (err) {
    if (syntaxErrorReturnsNone) return [false, null];
    throw new YamlSubsetError(formatYamlParseError(err));
  }

  if (!docs || docs.length === 0) {
    return [false, null];
  }

  const firstDoc = docs[0];
  if (firstDoc.errors && firstDoc.errors.length > 0) {
    if (syntaxErrorReturnsNone) return [false, null];
    throw new YamlSubsetError(formatYamlParseError(firstDoc.errors[0]));
  }

  // Enforce YAML 1.1 tab ban outside quoted/block scalars and comments.
  const tabOffset = findForbiddenTabOffset(firstDoc.contents?.srcToken);
  if (tabOffset !== null) {
    if (syntaxErrorReturnsNone) return [false, null];
    const line = lineNumberAtOffset(normalized, tabOffset);
    throw new YamlSubsetError(
      `Invalid YAML syntax on line ${line}: found character '\\t' that cannot start any token`,
    );
  }

  if (hasExplicitDirectives(firstDoc)) {
    throw new YamlSubsetError("YAML directives are not allowed.");
  }

  const rootNode = firstDoc.contents;
  if (rootNode === null || rootNode === undefined) {
    return [false, null];
  }
  if (isScalar(rootNode) && (rootNode.value === null || rootNode.value === "")) {
    // Comment-only or whitespace-only document.
    if (!rootNode.type || rootNode.type === "PLAIN") {
      return [false, null];
    }
  }

  if (requireMapping && !isMap(rootNode)) {
    if (syntaxErrorReturnsNone) return [false, null];
    throw new YamlSubsetError("YAML block must be a key-value mapping.");
  }

  const walker = new SubsetAstWalker({ maxDepth, maxNodes });
  const value = walker.walkValue(rootNode, 0);

  if (docs.length > 1) {
    throw new YamlSubsetError("Multiple YAML documents are not allowed.");
  }

  return [true, value];
}

/**
 * Parse `source` under the pinned failsafe YAML subset.
 */
export function parseYamlSubset(
  source,
  {
    maxBytes = DEFAULT_MAX_BYTES,
    maxDepth = DEFAULT_MAX_DEPTH,
    maxNodes = DEFAULT_MAX_NODES,
    requireMapping = true,
    allowLeadingBom = true,
  } = {},
) {
  const [ok, value] = parseSingleDocument(source, {
    maxBytes,
    maxDepth,
    maxNodes,
    requireMapping,
    syntaxErrorReturnsNone: false,
    disallowedCharReturnsNone: false,
    allowLeadingBom,
  });
  if (!ok) {
    throw new YamlSubsetError("YAML block must be a non-empty mapping.");
  }
  return value;
}

/**
 * Parse a potential front-matter block as a failsafe YAML mapping.
 *
 * Returns `[false, null]` when `source` is empty, contains a disallowed
 * control/line-break/BOM/surrogate character (C23), is a scalar or sequence,
 * or is ordinary text that does not parse as a YAML mapping.
 *
 * Throws `YamlSubsetError` only when the root IS a YAML mapping that uses
 * forbidden features (anchors, aliases, tags, directives, duplicate keys,
 * multiple documents, or exceeded depth/item bounds).
 */
export function parseYamlMappingOrNone(
  source,
  {
    maxBytes = DEFAULT_MAX_BYTES,
    maxDepth = DEFAULT_MAX_DEPTH,
    maxNodes = DEFAULT_MAX_NODES,
    allowLeadingBom = false,
  } = {},
) {
  const [ok, value] = parseSingleDocument(source, {
    maxBytes,
    maxDepth,
    maxNodes,
    requireMapping: true,
    syntaxErrorReturnsNone: true,
    disallowedCharReturnsNone: true,
    allowLeadingBom,
  });
  if (!ok) {
    return [false, null];
  }
  return [true, value];
}
