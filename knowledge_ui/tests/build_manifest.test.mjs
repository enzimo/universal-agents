import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const UI_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const MANIFEST_PATH = path.join(UI_DIR, "bundle-manifest.json");
const VITE_BIN = path.join(UI_DIR, "node_modules", "vite", "bin", "vite.js");

test("vite build into a custom --outDir leaves knowledge_ui/bundle-manifest.json untouched (C106)", t => {
  if (!fs.existsSync(VITE_BIN)) {
    t.skip("knowledge_ui/node_modules is not installed");
    return;
  }
  const beforeBytes = fs.readFileSync(MANIFEST_PATH);
  const beforeMtimeMs = fs.statSync(MANIFEST_PATH).mtimeMs;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "ua-kb-outdir-test-"));
  try {
    execFileSync(process.execPath, [VITE_BIN, "build", "--outDir", tmpDir], {
      cwd: UI_DIR,
      stdio: "pipe",
    });
    assert.ok(fs.existsSync(path.join(tmpDir, "index.html")), "custom outDir should emit index.html");
    assert.ok(
      fs.existsSync(path.join(tmpDir, "assets", "knowledge-app.js")),
      "custom outDir should emit assets/knowledge-app.js",
    );
    assert.ok(
      fs.existsSync(path.join(tmpDir, "THIRD_PARTY_LICENSES.txt")),
      "custom outDir should emit THIRD_PARTY_LICENSES.txt",
    );
    const afterBytes = fs.readFileSync(MANIFEST_PATH);
    const afterMtimeMs = fs.statSync(MANIFEST_PATH).mtimeMs;
    assert.ok(beforeBytes.equals(afterBytes), "tracked bundle-manifest.json contents must not change");
    assert.equal(afterMtimeMs, beforeMtimeMs, "tracked bundle-manifest.json must not be rewritten");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
