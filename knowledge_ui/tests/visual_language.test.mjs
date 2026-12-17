import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { collectSourceHashes } from "../scripts/write-bundle-manifest.mjs";
import {
  ComponentValidationError,
  DesignValidationError,
  VISUAL_LANGUAGE_REGISTRY,
  isSafeImageSrc,
  isSafeLinkHref,
  mulberry32,
  parseComponentYaml,
  parseFrontMatter,
  renderComponentHtml,
  renderCoverSvg,
  resolvePageDesignLenient,
  rewriteDesignFrontMatter,
  stripFrontMatter,
  validateComponent,
  validatePageDesign,
} from "../src/visual_language/index.mjs";

const TESTS_DIR = path.dirname(fileURLToPath(import.meta.url));
const UI_DIR = path.resolve(TESTS_DIR, "..");
const REPO_ROOT = path.resolve(UI_DIR, "..");
const VL_DIR = path.join(REPO_ROOT, "visual_language");

function readJson(relPath) {
  return JSON.parse(fs.readFileSync(path.join(VL_DIR, relPath), "utf8"));
}

test("shared registry exposes 11 styles, 13 accents, 7 covers, 7 types, 3 layouts, 10 components", () => {
  assert.equal(Object.keys(VISUAL_LANGUAGE_REGISTRY.styles).length, 11);
  assert.equal(Object.keys(VISUAL_LANGUAGE_REGISTRY.accents).length, 13);
  assert.equal(Object.keys(VISUAL_LANGUAGE_REGISTRY.covers).length, 7);
  assert.equal(Object.keys(VISUAL_LANGUAGE_REGISTRY.types).length, 7);
  assert.equal(Object.keys(VISUAL_LANGUAGE_REGISTRY.layouts).length, 3);
  assert.equal(Object.keys(VISUAL_LANGUAGE_REGISTRY.components).length, 10);
});

test("front_matter.json parse_cases match Python parser and validator identically (A2, C08, C15, C18, C23, C24)", () => {
  const fixtures = readJson("fixtures/front_matter.json");
  assert.ok(fixtures.parse_cases.length >= 25);

  for (const tc of fixtures.parse_cases) {
    const parsed = parseFrontMatter(tc.source);
    if (Object.prototype.hasOwnProperty.call(tc, "has_front_matter")) {
      assert.equal(parsed.hasFrontMatter, tc.has_front_matter, `hasFrontMatter mismatch: ${tc.id}`);
    }
    if (Object.prototype.hasOwnProperty.call(tc, "expected_data")) {
      assert.deepEqual(parsed.data, tc.expected_data, `data mismatch: ${tc.id}`);
    }
    if (Object.prototype.hasOwnProperty.call(tc, "expected_stripped_body")) {
      assert.equal(
        stripFrontMatter(tc.source),
        tc.expected_stripped_body,
        `stripFrontMatter mismatch: ${tc.id}`,
      );
    }

    if (tc.unreadable_error) {
      assert.ok(parsed.hasFrontMatter, `expected unreadable front matter: ${tc.id}`);
      assert.ok(
        parsed.unreadableReason &&
          parsed.unreadableReason.toLowerCase().includes(tc.unreadable_error.toLowerCase()),
        `expected unreadableReason containing '${tc.unreadable_error}' for ${tc.id}, got '${parsed.unreadableReason}'`,
      );
      assert.equal(validatePageDesign(tc.source), null, `unreadable without design should allow write: ${tc.id}`);
      assert.equal(resolvePageDesignLenient(tc.source), null, `unreadable should resolve null: ${tc.id}`);
      continue;
    }

    if (tc.expect_error) {
      assert.throws(
        () => validatePageDesign(tc.source),
        err => {
          assert.ok(err instanceof DesignValidationError, `${tc.id}: expected DesignValidationError`);
          assert.ok(
            err.message.toLowerCase().includes(tc.expect_error.toLowerCase()),
            `${tc.id}: expected '${tc.expect_error}' in '${err.message}'`,
          );
          return true;
        },
        `expected validatePageDesign to throw for ${tc.id}`,
      );
      if (tc.has_front_matter === false) {
        assert.equal(
          resolvePageDesignLenient(tc.source),
          null,
          `resolvePageDesignLenient should be null for unparsed ${tc.id}`,
        );
      }
    } else {
      const design = validatePageDesign(tc.source);
      assert.deepEqual(design, tc.expected_design, `validatePageDesign mismatch: ${tc.id}`);
      assert.deepEqual(
        resolvePageDesignLenient(tc.source),
        tc.expected_design,
        `resolvePageDesignLenient mismatch: ${tc.id}`,
      );
    }
  }
});

test("resolvePageDesignLenient ignores unknown values and non-mapping design safely (A2)", () => {
  const unknownAll = [
    "---",
    "design:",
    "  style: nonexistent-style",
    "  accent: ultraviolet",
    "  cover: holographic",
    "  type: comic",
    "  layout: billboard",
    "  extra_key: ignored",
    "---",
    "Body.",
  ].join("\n");
  assert.deepEqual(resolvePageDesignLenient(unknownAll), {
    style: "studio",
    accent: "indigo",
    cover: "facets",
    type: "literary",
    layout: "reference",
  });

  const partialUnknown = [
    "---",
    "design:",
    "  style: blueprint",
    "  accent: unknown-color",
    "  cover: topo",
    "---",
    "Body.",
  ].join("\n");
  assert.deepEqual(resolvePageDesignLenient(partialUnknown), {
    style: "blueprint",
    accent: "cyan",
    cover: "topo",
    type: "technical",
    layout: "reference",
  });

  assert.equal(resolvePageDesignLenient("---\ndesign: studio\n---\nBody.\n"), null);
});

test("front matter rejects lone surrogates in design blocks while leaving prose untouched (C15, C18)", () => {
  const withDesign = "---\ndesign:\n  style: studio\ntitle: bad\ud800val\n---\nBody.\n";
  assert.equal(parseFrontMatter(withDesign).hasFrontMatter, false);
  assert.throws(
    () => validatePageDesign(withDesign),
    err => err instanceof DesignValidationError && /surrogate/i.test(err.message),
  );

  const withoutDesign = "---\ntitle: bad\ud800val\n---\nBody.\n";
  assert.equal(parseFrontMatter(withoutDesign).hasFrontMatter, false);
  assert.equal(validatePageDesign(withoutDesign), null);
});

test("front_matter.json rewrite_cases match byte-for-byte preservation and refusals (C08, C16, C25)", () => {
  const fixtures = readJson("fixtures/front_matter.json");
  assert.ok(fixtures.rewrite_cases.length >= 10);

  for (const tc of fixtures.rewrite_cases) {
    if (tc.expect_error) {
      assert.throws(
        () => rewriteDesignFrontMatter(tc.source, tc.new_design),
        err => {
          assert.ok(err instanceof DesignValidationError, `${tc.id}: expected DesignValidationError`);
          assert.ok(
            err.message.includes(tc.expect_error),
            `${tc.id}: expected '${tc.expect_error}' in '${err.message}'`,
          );
          return true;
        },
        `expected rewrite refusal for ${tc.id}`,
      );
    } else {
      const actual = rewriteDesignFrontMatter(tc.source, tc.new_design);
      assert.equal(actual, tc.expected, `rewrite mismatch: ${tc.id}`);
    }
  }
});

test("components.json valid_cases, refused_cases, and data_trim_cases match Python identically (A3, C01, C08, C18, C29)", () => {
  const fixtures = readJson("fixtures/components.json");
  assert.ok(fixtures.valid_cases.length >= 10);
  assert.ok(fixtures.refused_cases.length >= 20);

  for (const tc of fixtures.valid_cases) {
    const parsed = parseComponentYaml(tc.kind, tc.source);
    assert.deepEqual(parsed, tc.expected_data, `parsed data mismatch: ${tc.id}`);

    const html = renderComponentHtml(tc.kind, parsed);
    assert.equal(html, tc.expected_html, `HTML mismatch: ${tc.id}`);
    assert.doesNotMatch(html, /\b(?:style|class|id)\s*=/i, `forbidden attr in ${tc.id}`);
    assert.doesNotMatch(html, /<script\b/i, `script tag in ${tc.id}`);
    assert.doesNotMatch(html, /\bon[a-z]+\s*=/i, `event handler in ${tc.id}`);

    if (tc.expected_offline_html) {
      const offlineHtml = renderComponentHtml(tc.kind, parsed, { offline: true });
      assert.equal(offlineHtml, tc.expected_offline_html, `offline HTML mismatch: ${tc.id}`);
    }
  }

  for (const tc of fixtures.refused_cases) {
    assert.throws(
      () => {
        if (Object.prototype.hasOwnProperty.call(tc, "source")) {
          parseComponentYaml(tc.kind, tc.source);
        } else {
          validateComponent(tc.kind, tc.data);
        }
      },
      err => {
        assert.ok(err instanceof ComponentValidationError, `${tc.id}: expected ComponentValidationError`);
        assert.ok(
          err.message.toLowerCase().includes(tc.expect_error.toLowerCase()),
          `${tc.id}: expected '${tc.expect_error}' in '${err.message}'`,
        );
        return true;
      },
      `expected component refusal for ${tc.id}`,
    );
  }

  for (const tc of fixtures.data_trim_cases || []) {
    const normalized = validateComponent(tc.kind, tc.data);
    assert.deepEqual(normalized, tc.expected_data, `trim mismatch: ${tc.id}`);
  }
});

test("URL safety helpers refuse lone surrogates and enforce blob flag consistently (C01, C18)", () => {
  assert.equal(isSafeLinkHref("/knowledge?space=team&page=home"), true);
  assert.equal(isSafeLinkHref("https://example.org/doc"), true);
  assert.equal(isSafeLinkHref("/bad\ud800path"), false);
  assert.equal(isSafeLinkHref("javascript:alert(1)"), false);

  const blobUrl = "blob:https://example.org/550e8400-e29b-41d4-a716-446655440000";
  assert.equal(isSafeImageSrc(blobUrl, { allowBlob: false }), false);
  assert.equal(isSafeImageSrc(blobUrl, { allowBlob: true }), true);
  assert.equal(isSafeImageSrc("data:image/png;base64,iVBORw0KGgo="), true);
  assert.equal(isSafeImageSrc("data:image/png;base64,iVBOR\ud800"), false);
});

test("covers.json PRNG values and deterministic SVG covers match Python identically (C20)", () => {
  const fixtures = readJson("fixtures/covers.json");
  assert.ok(fixtures.prng_cases.length >= 5);

  for (const tc of fixtures.prng_cases) {
    const rand = mulberry32(tc.seed);
    const actual = Array.from({ length: tc.values.length }, () => rand());
    assert.deepEqual(actual, tc.values, `PRNG sequence mismatch for seed=${JSON.stringify(tc.seed)}`);
  }

  for (const cover of Object.keys(VISUAL_LANGUAGE_REGISTRY.covers)) {
    const light = renderCoverSvg(cover, "indigo", "team/release-page", { dark: false });
    const dark = renderCoverSvg(cover, "indigo", "team/release-page", { dark: true });
    if (cover === "none") {
      assert.equal(light, "");
      assert.equal(dark, "");
      continue;
    }
    assert.ok(light.startsWith("<svg "), `${cover} light should render <svg>`);
    assert.ok(dark.startsWith("<svg "), `${cover} dark should render <svg>`);
    assert.notEqual(light, dark, `${cover} light and dark variants should differ`);
    assert.doesNotMatch(light, /https?:\/\//i, `${cover} must have zero external URLs`);
    assert.doesNotMatch(dark, /<script\b/i, `${cover} must contain no scripts`);
    // Deterministic across calls.
    assert.equal(
      light,
      renderCoverSvg(cover, "indigo", "team/release-page", { dark: false }),
      `${cover} should be deterministic`,
    );
  }
});

test("bundled visual_language/fonts/*.woff2 match installed @fontsource packages byte for byte (C19)", t => {
  const fontsourceMap = [
    ["@fontsource-variable/inter", "inter-latin-wght-normal.woff2"],
    ["@fontsource-variable/inter", "inter-latin-wght-italic.woff2"],
    ["@fontsource-variable/fraunces", "fraunces-latin-full-normal.woff2"],
    ["@fontsource-variable/fraunces", "fraunces-latin-full-italic.woff2"],
    ["@fontsource-variable/newsreader", "newsreader-latin-wght-normal.woff2"],
    ["@fontsource-variable/newsreader", "newsreader-latin-wght-italic.woff2"],
    ["@fontsource-variable/jetbrains-mono", "jetbrains-mono-latin-wght-normal.woff2"],
    ["@fontsource/instrument-serif", "instrument-serif-latin-400-normal.woff2"],
    ["@fontsource/instrument-serif", "instrument-serif-latin-400-italic.woff2"],
    ["@fontsource-variable/space-grotesk", "space-grotesk-latin-wght-normal.woff2"],
  ];

  const fontsDir = path.join(VL_DIR, "fonts");
  const committedWoff2 = fs
    .readdirSync(fontsDir)
    .filter(name => name.endsWith(".woff2"))
    .sort();
  const expectedNames = fontsourceMap.map(([, file]) => file).sort();
  assert.deepEqual(committedWoff2, expectedNames, "committed woff2 set should match fontsource map");

  const cssText = fs.readFileSync(path.join(VL_DIR, "visual_language.css"), "utf8");
  const cssFontRefs = Array.from(
    new Set(Array.from(cssText.matchAll(/url\("\.\/fonts\/([^"]+\.woff2)"\)/g), m => m[1])),
  ).sort();
  assert.deepEqual(cssFontRefs, expectedNames, "visual_language.css should reference every bundled font");

  const licensesText = fs.readFileSync(path.join(fontsDir, "LICENSES.txt"), "utf8");
  assert.ok(licensesText.includes("SIL OPEN FONT LICENSE Version 1.1"));

  const pkgJson = JSON.parse(fs.readFileSync(path.join(UI_DIR, "package.json"), "utf8"));
  const checkedPackages = new Set();
  for (const [pkgName, fileName] of fontsourceMap) {
    const pkgDir = path.join(UI_DIR, "node_modules", ...pkgName.split("/"));
    if (!fs.existsSync(pkgDir)) {
      t.skip(`node_modules/${pkgName} is not installed`);
      return;
    }
    const committedBytes = fs.readFileSync(path.join(fontsDir, fileName));
    const pkgBytes = fs.readFileSync(path.join(pkgDir, "files", fileName));
    assert.ok(
      committedBytes.equals(pkgBytes),
      `visual_language/fonts/${fileName} must be byte-identical to ${pkgName}/files/${fileName}`,
    );
    if (!checkedPackages.has(pkgName)) {
      checkedPackages.add(pkgName);
      const installedVersion = JSON.parse(
        fs.readFileSync(path.join(pkgDir, "package.json"), "utf8"),
      ).version;
      assert.equal(
        pkgJson.devDependencies?.[pkgName],
        installedVersion,
        `${pkgName} devDependency should be pinned to ${installedVersion}`,
      );
      assert.ok(
        licensesText.includes(`${pkgName} ${installedVersion} (OFL-1.1)`),
        `LICENSES.txt must record ${pkgName} ${installedVersion}`,
      );
    }
  }
});

test("bundle manifest source collector tracks shared visual_language registry, CSS, and fonts (C10)", () => {
  const hashes = collectSourceHashes({ repoRoot: REPO_ROOT, uiDir: UI_DIR });
  assert.ok(hashes["visual_language/registry.json"], "registry.json must be hashed");
  assert.ok(hashes["visual_language/visual_language.css"], "visual_language.css must be hashed");
  assert.ok(hashes["visual_language/fonts/LICENSES.txt"], "fonts/LICENSES.txt must be hashed");
  assert.ok(
    hashes["visual_language/fonts/inter-latin-wght-normal.woff2"],
    "bundled woff2 fonts must be hashed",
  );
});
