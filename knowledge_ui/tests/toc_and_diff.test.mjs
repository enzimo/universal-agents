import test from "node:test";
import assert from "node:assert/strict";

import {
  DIFF_LIMIT,
  extractToc,
  lineDiff,
  visualLineDiff,
  wordDiff,
} from "../src/markdown/index.mjs";

test("extractToc builds deduplicated slugs and ignores headings inside code fences", () => {
  const md = [
    "# Overview",
    "",
    "```bash",
    "# Not a heading inside code",
    "```",
    "",
    "## Setup `v2` & [[deploy-guide|Deploy]]",
    "",
    "## Overview",
    "",
    "### Overview",
  ].join("\n");

  const toc = extractToc(md);
  assert.deepEqual(toc, [
    { level: 1, text: "Overview", slug: "overview" },
    { level: 2, text: "Setup v2 & Deploy", slug: "setup-v2-deploy" },
    { level: 2, text: "Overview", slug: "overview-2" },
    { level: 3, text: "Overview", slug: "overview-3" },
  ]);

  // Colliding explicit numbered headings (`A`, `A`, `A 2`) must still get unique anchors (C58).
  const colliding = extractToc("# A\n\n# A\n\n# A 2\n\n# A");
  const slugs = colliding.map(entry => entry.slug);
  assert.equal(new Set(slugs).size, slugs.length, `Duplicate TOC anchors: ${slugs.join(", ")}`);
  assert.deepEqual(slugs, ["a", "a-2", "a-2-2", "a-3"]);
});

test("visualLineDiff reuses shared DIFF_LIMIT/lineDiff and computes inline word segments (C02)", () => {
  assert.equal(DIFF_LIMIT, 250000);
  const base = lineDiff("a\nb", "a\nc");
  assert.equal(base.length, 3);

  const before = [
    "# Release process",
    "1. Run unit tests.",
    "2. Tag the release.",
  ].join("\n");
  const after = [
    "# Release process",
    "1. Run unit and browser tests.",
    "2. Tag the release.",
    "3. Announce in team chat.",
  ].join("\n");

  const diff = visualLineDiff(before, after);
  assert.equal(diff.tooLarge, false);
  assert.equal(diff.removedCount, 1);
  assert.equal(diff.addedCount, 2);

  const removedRow = diff.rows.find(r => r.kind === "removed");
  const pairedAddedRow = diff.rows.find(r => r.kind === "added" && r.afterLine === 2);
  assert.ok(removedRow);
  assert.ok(pairedAddedRow);
  assert.equal(
    pairedAddedRow.segments.some(seg => seg.kind === "added" && seg.text.includes("and browser")),
    true,
  );
  assert.equal(
    pairedAddedRow.segments.some(seg => seg.kind === "same" && seg.text.includes("tests")),
    true,
  );
});

test("visualLineDiff and wordDiff respect size bounds gracefully", () => {
  const bigA = Array.from({ length: 600 }, (_, i) => `line ${i}`).join("\n");
  const bigB = Array.from({ length: 600 }, (_, i) => `other ${i}`).join("\n");
  const tooLarge = visualLineDiff(bigA, bigB);
  assert.equal(tooLarge.tooLarge, true);
  assert.equal(tooLarge.rows, null);

  // Oversized single-line word diff falls back cleanly to whole-line segments.
  const longA = Array.from({ length: 250 }, (_, i) => `w${i}`).join(" ");
  const longB = Array.from({ length: 250 }, (_, i) => `z${i}`).join(" ");
  const wordResult = wordDiff(longA, longB);
  assert.equal(wordResult.beforeSegments.length, 1);
  assert.equal(wordResult.beforeSegments[0].kind, "removed");
  assert.equal(wordResult.afterSegments.length, 1);
  assert.equal(wordResult.afterSegments[0].kind, "added");
});
