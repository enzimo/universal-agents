import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { getSchema } from "@tiptap/core";
import { Node as PMNode } from "@tiptap/pm/model";

import {
  KNOWN_BLOCK_TYPES,
  KNOWN_INLINE_TYPES,
  KNOWN_MARK_ATTRS,
  KNOWN_MARK_TYPES,
  KNOWN_NODE_ATTRS,
  checkVisualEditorFidelity,
  serializeDocChecked,
} from "../src/markdown/codec.mjs";
import {
  CODE_LANGUAGES,
  TIPTAP_DEFAULT_MARK_ATTRS,
  TIPTAP_DEFAULT_NODE_ATTRS,
  TOP_LEVEL_BLOCK_TYPES,
  createKnowledgeExtensions,
  detectTriggerContext,
  filterSlashCommands,
} from "../src/editor/extensions.mjs";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const TOP_LEVEL_SET = new Set(TOP_LEVEL_BLOCK_TYPES);

test("TipTap ProseMirror schema matches codec types and attributes with no unmodeled attrs (C66.3)", () => {
  const extensions = createKnowledgeExtensions();
  const schema = getSchema(extensions);

  for (const [nodeName, nodeType] of Object.entries(schema.nodes)) {
    const isKnown = KNOWN_BLOCK_TYPES.has(nodeName) || KNOWN_INLINE_TYPES.has(nodeName);
    assert.equal(isKnown, true, `Unexpected ProseMirror node type: ${nodeName}`);

    const allowedAttrs = new Set([
      ...(KNOWN_NODE_ATTRS[nodeName] || []),
      ...(TIPTAP_DEFAULT_NODE_ATTRS[nodeName] || []),
      ...(TOP_LEVEL_SET.has(nodeName) ? ["sourceBlockId"] : []),
    ]);
    for (const attrName of Object.keys(nodeType.spec.attrs || {})) {
      assert.equal(
        allowedAttrs.has(attrName),
        true,
        `Unmodeled attribute ${nodeName}.${attrName} would be silently dropped on save`,
      );
    }
  }

  for (const [markName, markType] of Object.entries(schema.marks)) {
    assert.equal(KNOWN_MARK_TYPES.has(markName), true, `Unexpected ProseMirror mark type: ${markName}`);
    const allowedAttrs = new Set([
      ...(KNOWN_MARK_ATTRS[markName] || []),
      ...(TIPTAP_DEFAULT_MARK_ATTRS[markName] || []),
    ]);
    for (const attrName of Object.keys(markType.spec.attrs || {})) {
      assert.equal(
        allowedAttrs.has(attrName),
        true,
        `Unmodeled mark attribute ${markName}.${attrName} would be silently dropped on save`,
      );
    }
  }
});

test("Code mark allows co-occurring marks (C66.1), table cells hold one paragraph (C66.2), Link validates URLs & code languages exclude mermaid (C66.4)", () => {
  const extensions = createKnowledgeExtensions();
  const schema = getSchema(extensions);

  // C66.1: Code mark excludes nothing so bold/italic/link combine with inline code.
  assert.equal(schema.marks.code.spec.excludes, "");
  const md = "Run **`pytest`** or see [`ls`](https://example.test/docs) and *`git status`*.";
  const fidelity = checkVisualEditorFidelity(md);
  assert.equal(fidelity.safeForVisual, true);
  const pmDoc = PMNode.fromJSON(schema, fidelity.doc);
  pmDoc.check();
  const checked = serializeDocChecked(pmDoc.toJSON(), fidelity.sourceMap);
  assert.equal(checked.ok, true, checked.error);
  assert.equal(checked.markdown, md);

  // C66.2, C94.2: TableHeader, TableCell, and FootnoteDefinition declare single-paragraph content.
  assert.equal(schema.nodes.tableHeader.spec.content, "paragraph");
  assert.equal(schema.nodes.tableCell.spec.content, "paragraph");
  assert.equal(schema.nodes.footnoteDefinition.spec.content, "paragraph");

  // C66.4: Link extension rejects unsafe protocols and accepts safe ones.
  const linkExt = extensions.find(ext => ext.name === "link");
  assert.ok(linkExt, "Link extension must be present");
  assert.equal(linkExt.options.validate("https://example.test/a"), true);
  assert.equal(linkExt.options.validate("/knowledge?space=team"), true);
  assert.equal(linkExt.options.validate("#overview"), true);
  assert.equal(linkExt.options.validate("mailto:docs@example.test"), true);
  assert.equal(linkExt.options.validate("javascript:alert(1)"), false);
  assert.equal(linkExt.options.validate("vbscript:msgbox(1)"), false);
  assert.equal(linkExt.options.validate("data:text/html,<script>1</script>"), false);

  // C66.4: Code block language choices exclude "mermaid".
  assert.equal(
    CODE_LANGUAGES.some(opt => opt.value.toLowerCase() === "mermaid"),
    false,
  );
});

function assertNoNewlinesInNonCodeText(node, relPath) {
  if (!node || typeof node !== "object") return;
  if (node.type === "codeBlock" || node.type === "rawMarkdownBlock") return;
  if (node.type === "text" && typeof node.text === "string") {
    assert.equal(
      /[\r\n]/.test(node.text),
      false,
      `Found raw newline in ProseMirror text node of ${relPath}: ${JSON.stringify(node.text)}`,
    );
  }
  if (Array.isArray(node.content)) {
    for (const child of node.content) {
      assertNoNewlinesInNonCodeText(child, relPath);
    }
  }
}

test("every visual-editable tracked Markdown file in the repository passes real ProseMirror Node.fromJSON, pmDoc.check(), no-newline invariant (C78), and byte-for-byte serializeDocChecked", t => {
  const extensions = createKnowledgeExtensions();
  const schema = getSchema(extensions);

  if (!fs.existsSync(path.join(REPO_ROOT, ".git"))) {
    t.skip("Skipping git-tracked Markdown corpus scan outside a git checkout.");
    return;
  }

  let tracked;
  try {
    tracked = execFileSync("git", ["ls-files", "*.md"], {
      cwd: REPO_ROOT,
      encoding: "utf8",
    })
      .split(/\r?\n/)
      .map(s => s.trim())
      .filter(Boolean);
  } catch (err) {
    t.skip(`Skipping git-tracked Markdown corpus scan: ${err.message}`);
    return;
  }

  const requiredFiles = ["README.md", "QUICKSTART.md", "AGENTS.md", "ui/DESIGN.md"];
  for (const name of requiredFiles) {
    assert.equal(
      tracked.includes(name),
      true,
      `Expected tracked Markdown file ${name} in repository corpus`,
    );
  }

  let visualFiles = 0;
  for (const relPath of tracked) {
    const absPath = path.join(REPO_ROOT, relPath);
    if (!fs.existsSync(absPath)) continue;
    const source = fs.readFileSync(absPath, "utf8");
    const fidelity = checkVisualEditorFidelity(source);
    if (!fidelity.safeForVisual) continue;
    visualFiles += 1;
    assertNoNewlinesInNonCodeText(fidelity.doc, relPath);
    let pmDoc;
    try {
      pmDoc = PMNode.fromJSON(schema, fidelity.doc);
      pmDoc.check();
    } catch (err) {
      assert.fail(`ProseMirror schema check failed on ${relPath}: ${err.message}`);
    }
    const checked = serializeDocChecked(pmDoc.toJSON(), fidelity.sourceMap);
    assert.equal(checked.ok, true, `Save check failed on ${relPath}: ${checked.error}`);
    assert.equal(checked.markdown, source, `Round-trip mismatch on ${relPath}`);
  }
  assert.ok(visualFiles > 0, "Expected at least one visual-editable repository Markdown file");
});

test("detectTriggerContext and filterSlashCommands handle / slash and [[ wikilink triggers", () => {
  assert.deepEqual(detectTriggerContext("/"), { kind: "slash", query: "", matchLength: 1 });
  assert.deepEqual(detectTriggerContext("Hello /merm"), {
    kind: "slash",
    query: "merm",
    matchLength: 5,
  });
  assert.equal(detectTriggerContext("https://example.test/path"), null);

  assert.deepEqual(detectTriggerContext("See [["), {
    kind: "wikilink",
    query: "",
    matchLength: 2,
  });
  assert.deepEqual(detectTriggerContext("See [[deploy"), {
    kind: "wikilink",
    query: "deploy",
    matchLength: 8,
  });
  assert.equal(detectTriggerContext("Already [[closed]] text"), null);

  const mmd = filterSlashCommands("mermaid");
  assert.equal(mmd.length, 1);
  assert.equal(mmd[0].id, "mermaidBlock");
});
