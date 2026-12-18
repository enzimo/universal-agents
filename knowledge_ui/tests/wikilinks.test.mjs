import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  SLUG_MAX_CHARS,
  extractWikilinks,
  parseWikilinkParts,
  slugify,
} from "../src/markdown/index.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SHARED_FIXTURE_PATH = path.resolve(
  __dirname,
  "..",
  "..",
  "tests",
  "fixtures",
  "knowledge_wikilinks.json",
);

test("extractWikilinks matches every shared Python/JS wikilink fixture (C14)", () => {
  const fixture = JSON.parse(fs.readFileSync(SHARED_FIXTURE_PATH, "utf-8"));
  assert.ok(Array.isArray(fixture.cases) && fixture.cases.length >= 10);
  for (const item of fixture.cases) {
    const got = extractWikilinks(item.source_space, item.text).map(link => ({
      raw_target: link.rawTarget,
      label: link.label,
      target_space: link.targetSpace,
      target_slug: link.targetSlug,
    }));
    const expected = item.expected_links.map(link => ({
      raw_target: link.raw_target,
      label: link.label,
      target_space: link.target_space,
      target_slug: link.target_slug,
    }));
    assert.deepEqual(
      got,
      expected,
      `Shared wikilink fixture mismatch for case "${item.name}"`,
    );
  }
});

test("slugify normalizes Unicode accents, punctuation, and 80-char limit", () => {
  assert.equal(slugify("GitHub Release Process"), "github-release-process");
  assert.equal(slugify("Café & Résumé"), "cafe-resume");
  assert.equal(slugify("   ---   "), "");
  const longTitle = "word ".repeat(30).trim();
  const slug = slugify(longTitle);
  assert.ok(slug.length <= SLUG_MAX_CHARS);
  assert.ok(!slug.endsWith("-"));
});

test("parseWikilinkParts enforces team/personal space rules", () => {
  assert.equal(parseWikilinkParts("team", "personal/diary"), null);
  assert.equal(parseWikilinkParts("team", "unknown/page"), null);
  assert.equal(parseWikilinkParts("team", "   "), null);

  const cross = parseWikilinkParts("personal", "team/Release Guide", "Guide");
  assert.deepEqual(
    {
      targetSpace: cross.targetSpace,
      targetSlug: cross.targetSlug,
      label: cross.label,
    },
    {
      targetSpace: "team",
      targetSlug: "release-guide",
      label: "Guide",
    },
  );
});
