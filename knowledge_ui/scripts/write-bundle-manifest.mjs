#!/usr/bin/env node
/**
 * Computes and writes `knowledge_ui/bundle-manifest.json` recording SHA-256
 * hashes of all `knowledge_ui/` build inputs and emitted static bundle files
 * under `assistant_gateway/onboarding_web/assets/knowledge_app/` (C12).
 *
 * Verified without Node by `scripts/check_knowledge_bundle.py` and pytest.
 */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const UI_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const REPO_ROOT = path.resolve(UI_DIR, "..");
const BUNDLE_DIR = path.join(
  REPO_ROOT,
  "assistant_gateway",
  "onboarding_web",
  "assets",
  "knowledge_app",
);
const MANIFEST_PATH = path.join(UI_DIR, "bundle-manifest.json");

const SOURCE_TOP_FILES = [
  "index.html",
  "package-lock.json",
  "package.json",
  "vite.config.mjs",
];
const SOURCE_DIRS = ["scripts", "src"];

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

function collectSourceHashes() {
  const relPaths = [];
  for (const rel of SOURCE_TOP_FILES) {
    if (fs.existsSync(path.join(UI_DIR, rel))) {
      relPaths.push(rel);
    }
  }
  for (const dirName of SOURCE_DIRS) {
    for (const rel of collectTree(path.join(UI_DIR, dirName), UI_DIR)) {
      relPaths.push(rel);
    }
  }
  relPaths.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const hashes = {};
  for (const rel of relPaths) {
    hashes[rel] = sha256File(path.join(UI_DIR, rel));
  }
  return hashes;
}

function collectBundleHashes() {
  if (!fs.existsSync(BUNDLE_DIR)) {
    throw new Error(`Compiled bundle directory is missing: ${BUNDLE_DIR}`);
  }
  const relPaths = collectTree(BUNDLE_DIR, BUNDLE_DIR);
  relPaths.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const hashes = {};
  for (const rel of relPaths) {
    hashes[rel] = sha256File(path.join(BUNDLE_DIR, rel));
  }
  return hashes;
}

const manifest = {
  bundle_files: collectBundleHashes(),
  schema_version: 1,
  source_files: collectSourceHashes(),
};

fs.writeFileSync(MANIFEST_PATH, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
