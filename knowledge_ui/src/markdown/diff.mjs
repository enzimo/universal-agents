/**
 * Visual revision diff engine building inline word-level diffs on top of the
 * existing `lineDiff` and `DIFF_LIMIT` in `knowledge_render.mjs` (C02).
 */

import { DIFF_LIMIT, lineDiff } from "../../../assistant_gateway/onboarding_web/assets/knowledge_render.mjs";

export { DIFF_LIMIT, lineDiff };

// Upper bound on per-line token pairs for inline word diffing so very long
// single lines degrade cleanly to whole-line highlighting without freezing UI.
export const WORD_DIFF_LIMIT = 40000;

const TOKEN_SPLIT_RE = /(\s+|[^\s\w]+|\w+)/g;

function tokenizeLine(line) {
  return String(line ?? "").match(TOKEN_SPLIT_RE) || [];
}

function mergeSegments(segments) {
  const merged = [];
  for (const seg of segments) {
    if (!seg.text) continue;
    const prev = merged[merged.length - 1];
    if (prev && prev.kind === seg.kind) {
      prev.text += seg.text;
    } else {
      merged.push({ kind: seg.kind, text: seg.text });
    }
  }
  return merged;
}

/**
 * Computes inline word-level diff segments between one removed line and one
 * added line. Returns `{ beforeSegments, afterSegments }`.
 */
export function wordDiff(beforeLine, afterLine) {
  const aText = String(beforeLine ?? "");
  const bText = String(afterLine ?? "");
  if (aText === bText) {
    const seg = aText ? [{ kind: "same", text: aText }] : [];
    return { beforeSegments: seg, afterSegments: [...seg] };
  }
  const a = tokenizeLine(aText);
  const b = tokenizeLine(bText);
  if (a.length * b.length > WORD_DIFF_LIMIT) {
    return {
      beforeSegments: aText ? [{ kind: "removed", text: aText }] : [],
      afterSegments: bText ? [{ kind: "added", text: bText }] : [],
    };
  }
  const lengths = Array.from({ length: a.length + 1 }, () => new Array(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i -= 1) {
    for (let j = b.length - 1; j >= 0; j -= 1) {
      lengths[i][j] = a[i] === b[j]
        ? lengths[i + 1][j + 1] + 1
        : Math.max(lengths[i + 1][j], lengths[i][j + 1]);
    }
  }
  const beforeSegments = [];
  const afterSegments = [];
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) {
      beforeSegments.push({ kind: "same", text: a[i] });
      afterSegments.push({ kind: "same", text: b[j] });
      i += 1;
      j += 1;
    } else if (lengths[i + 1][j] >= lengths[i][j + 1]) {
      beforeSegments.push({ kind: "removed", text: a[i] });
      i += 1;
    } else {
      afterSegments.push({ kind: "added", text: b[j] });
      j += 1;
    }
  }
  while (i < a.length) {
    beforeSegments.push({ kind: "removed", text: a[i] });
    i += 1;
  }
  while (j < b.length) {
    afterSegments.push({ kind: "added", text: b[j] });
    j += 1;
  }
  return {
    beforeSegments: mergeSegments(beforeSegments),
    afterSegments: mergeSegments(afterSegments),
  };
}

/**
 * Produces numbered visual diff rows with inline word-level segments on paired
 * removed/added lines, respecting `DIFF_LIMIT`.
 */
export function visualLineDiff(before, after) {
  const rawLines = lineDiff(before, after);
  if (rawLines === null) {
    return { tooLarge: true, rows: null, addedCount: 0, removedCount: 0 };
  }

  const rows = [];
  let beforeNo = 1;
  let afterNo = 1;
  let addedCount = 0;
  let removedCount = 0;
  let idx = 0;

  while (idx < rawLines.length) {
    const entry = rawLines[idx];
    if (entry.kind === "same") {
      rows.push({
        kind: "same",
        line: entry.line,
        beforeLine: beforeNo,
        afterLine: afterNo,
        segments: entry.line ? [{ kind: "same", text: entry.line }] : [],
      });
      beforeNo += 1;
      afterNo += 1;
      idx += 1;
      continue;
    }

    // Group consecutive removed followed by consecutive added lines so paired lines get word diffs.
    const removed = [];
    while (idx < rawLines.length && rawLines[idx].kind === "removed") {
      removed.push(rawLines[idx].line);
      idx += 1;
    }
    const added = [];
    while (idx < rawLines.length && rawLines[idx].kind === "added") {
      added.push(rawLines[idx].line);
      idx += 1;
    }

    const pairCount = Math.min(removed.length, added.length);
    const pairedBefore = [];
    const pairedAfter = [];
    for (let p = 0; p < pairCount; p += 1) {
      const { beforeSegments, afterSegments } = wordDiff(removed[p], added[p]);
      pairedBefore.push(beforeSegments);
      pairedAfter.push(afterSegments);
    }

    for (let r = 0; r < removed.length; r += 1) {
      rows.push({
        kind: "removed",
        line: removed[r],
        beforeLine: beforeNo,
        afterLine: null,
        segments: r < pairCount
          ? pairedBefore[r]
          : (removed[r] ? [{ kind: "removed", text: removed[r] }] : []),
      });
      beforeNo += 1;
      removedCount += 1;
    }
    for (let a = 0; a < added.length; a += 1) {
      rows.push({
        kind: "added",
        line: added[a],
        beforeLine: null,
        afterLine: afterNo,
        segments: a < pairCount
          ? pairedAfter[a]
          : (added[a] ? [{ kind: "added", text: added[a] }] : []),
      });
      afterNo += 1;
      addedCount += 1;
    }
  }

  return { tooLarge: false, rows, addedCount, removedCount };
}
