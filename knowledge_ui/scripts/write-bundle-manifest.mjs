/**
 * Computes and writes `knowledge_ui/bundle-manifest.json` recording SHA-256
 * hashes of all `/knowledge` build inputs (both `knowledge_ui/` sources and
 * any shared repo modules compiled by Vite) and emitted static bundle files
 * under `assistant_gateway/onboarding_web/assets/knowledge_app/` (C12, C103).
 *
 * Invoked only by the Vite build plugin in `vite.config.mjs` so the manifest
 * cannot be refreshed without actually rebuilding the bundle.
 * Verified without Node by `scripts/check_knowledge_bundle.py` and pytest.
 */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const UI_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
export const REPO_ROOT = path.resolve(UI_DIR, "..");
export const BUNDLE_DIR = path.join(
  REPO_ROOT,
  "assistant_gateway",
  "onboarding_web",
  "assets",
  "knowledge_app",
);
export const MANIFEST_PATH = path.join(UI_DIR, "bundle-manifest.json");

export const SOURCE_TOP_FILES = [
  "index.html",
  "package-lock.json",
  "package.json",
  "vite.config.mjs",
];
export const SOURCE_DIRS = ["scripts", "src"];
export const SHARED_REPO_SOURCE_FILES = [
  "visual_language/registry.json",
  "visual_language/visual_language.css",
];
export const SHARED_REPO_SOURCE_DIRS = ["visual_language/fonts"];

export function compareCodeUnits(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

function toRepoPosix(absPath, repoRoot = REPO_ROOT) {
  const rel = path.relative(repoRoot, absPath).split(path.sep).join("/");
  if (!rel || rel === ".." || rel.startsWith("../") || path.isAbsolute(rel)) {
    return null;
  }
  return rel;
}

function sha256File(filePath) {
  return crypto.createHash("sha256").update(fs.readFileSync(filePath)).digest("hex");
}

function collectTree(rootDir, baseDir = rootDir, out = []) {
  if (!fs.existsSync(rootDir)) return out;
  for (const entry of fs.readdirSync(rootDir, { withFileTypes: true })) {
    const full = path.join(rootDir, entry.name);
    if (entry.isDirectory()) {
      collectTree(full, baseDir, out);
    } else if (entry.isFile()) {
      out.push(path.relative(baseDir, full).split(path.sep).join("/"));
    }
  }
  return out;
}

export function collectSourceHashes({
  repoRoot = REPO_ROOT,
  uiDir = UI_DIR,
  extraRepoFiles = [],
} = {}) {
  const relSet = new Set();
  for (const rel of SOURCE_TOP_FILES) {
    const full = path.join(uiDir, rel);
    if (fs.existsSync(full) && fs.statSync(full).isFile()) {
      const repoRel = toRepoPosix(full, repoRoot);
      if (repoRel) relSet.add(repoRel);
    }
  }
  for (const dirName of SOURCE_DIRS) {
    for (const rel of collectTree(path.join(uiDir, dirName), repoRoot)) {
      relSet.add(rel);
    }
  }
  for (const rel of SHARED_REPO_SOURCE_FILES) {
    const full = path.resolve(repoRoot, rel);
    if (fs.existsSync(full) && fs.statSync(full).isFile()) {
      const repoRel = toRepoPosix(full, repoRoot);
      if (repoRel) relSet.add(repoRel);
    }
  }
  for (const dirRel of SHARED_REPO_SOURCE_DIRS) {
    for (const rel of collectTree(path.resolve(repoRoot, dirRel), repoRoot)) {
      relSet.add(rel);
    }
  }
  for (const entry of extraRepoFiles) {
    const full = path.isAbsolute(entry) ? entry : path.resolve(repoRoot, entry);
    if (!fs.existsSync(full) || !fs.statSync(full).isFile()) continue;
    const repoRel = toRepoPosix(full, repoRoot);
    if (repoRel) relSet.add(repoRel);
  }
  const relPaths = Array.from(relSet).sort(compareCodeUnits);
  const hashes = {};
  for (const rel of relPaths) {
    hashes[rel] = sha256File(path.join(repoRoot, rel));
  }
  return hashes;
}

export function collectBundleHashes(bundleDir = BUNDLE_DIR) {
  if (!fs.existsSync(bundleDir)) {
    throw new Error(`Compiled bundle directory is missing: ${bundleDir}`);
  }
  const relPaths = collectTree(bundleDir, bundleDir);
  relPaths.sort(compareCodeUnits);
  const hashes = {};
  for (const rel of relPaths) {
    hashes[rel] = sha256File(path.join(bundleDir, rel));
  }
  return hashes;
}

export function writeBundleManifest({
  repoRoot = REPO_ROOT,
  uiDir = UI_DIR,
  bundleDir = BUNDLE_DIR,
  manifestPath = MANIFEST_PATH,
  extraRepoFiles = [],
} = {}) {
  const manifest = {
    bundle_files: collectBundleHashes(bundleDir),
    schema_version: 1,
    source_files: collectSourceHashes({ repoRoot, uiDir, extraRepoFiles }),
  };
  fs.writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
  return manifest;
}
