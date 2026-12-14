import test from "node:test";
import assert from "node:assert/strict";

import {
  checkVisualEditorFidelity,
  parseMarkdownToDoc,
  serializeDocToMarkdown,
} from "../src/markdown/index.mjs";

test("canonical Markdown round-trips deterministically across all A3 constructs", () => {
  const canonical = [
    "# Operations Playbook",
    "",
    "See [[release-process|Release Process]], [[team/ci-pipeline]], and [Docs](https://example.test/docs \"Team Docs\").",
    "",
    "Text with **bold**, *italic*, ~~strike~~, `inline code`, ``code with `tick` inside``, and $E = mc^2$ (not $5-$10 currency).[^1]",
    "",
    "Line one\\",
    "Line two after hard break.",
    "",
    "> [!WARNING] Check canary health",
    "> Verify error rates before promoting.",
    "",
    "> Outer quote",
    ">",
    "> > Nested quote",
    "",
    "---",
    "",
    "## Checklist",
    "",
    "- [x] Run unit tests",
    "- [ ] Verify browser probe",
    "",
    "## Numbered steps",
    "",
    "5. Tag release",
    "6. Publish bundle",
    "",
    "## Matrix",
    "",
    "| Service | Owner | Status |",
    "| :--- | :---: | ---: |",
    "| Gateway | [[team/platform\\|Platform]] | Ready |",
    "| Exporter | Ops | Done |",
    "",
    "$$",
    "\\sum_{i=1}^{n} x_i = S",
    "$$",
    "",
    "```mermaid",
    "flowchart LR",
    "  A[Build] --> B[Verify]",
    "```",
    "",
    "```python",
    "def greet(name: str) -> str:",
    "    return f\"hello {name}\"",
    "```",
    "",
    "[^1]: Footnote referencing [[home]].",
  ].join("\n");

  const check = checkVisualEditorFidelity(canonical);
  assert.equal(check.safeForVisual, true, `Expected canonical doc to round-trip cleanly; diff:\n${check.roundTripped}`);
  assert.equal(check.roundTripped, canonical);
  assert.equal(check.strippedUnsafeLinks, 0);

  // Second round-trip is idempotent.
  assert.equal(serializeDocToMarkdown(parseMarkdownToDoc(check.roundTripped)), canonical);
});

test("code block containing triple backticks chooses a longer fence on round-trip", () => {
  const md = [
    "````markdown",
    "```python",
    "print(1)",
    "```",
    "````",
  ].join("\n");
  const check = checkVisualEditorFidelity(md);
  assert.equal(check.safeForVisual, true);
  assert.equal(check.roundTripped, md);
});

test("preview sample page bodies pass fidelity check cleanly (C01)", () => {
  const previewBodies = [
    "## Shipping software\n\n- [[release-process|Release process]]\n- [[ci-pipeline|CI pipeline]]\n\n## Operations\n\n- [[on-call-handbook|On-call handbook]]",
    "## Steps\n\n1. Update `VERSION` and the changelog.\n2. Run the full test suite.\n3. Tag `vX.Y.Z` and push the tag.\n\nSee [[ci-pipeline]] for what runs on the tag, [[old-release-checklist|the old checklist]] for history, and [[rollback-plan]] when a release fails.",
    "Pushes run the fast suite. Tags also build the container and the docs.",
    "Acknowledge within five minutes, then open an incident thread.",
    "These instructions are retired. Restore this page to edit them again.",
    "Window seats, morning flights, hotels near the venue.",
  ];
  for (const body of previewBodies) {
    const check = checkVisualEditorFidelity(body);
    assert.equal(check.safeForVisual, true, `Preview body failed fidelity guard:\n${body}\n---\n${check.roundTripped}`);
  }
});

test("unmodeled block constructs survive visual edits untouched via opaque rawMarkdownBlock (C01)", () => {
  const withIndentedAndHtml = [
    "# Runbook",
    "",
    "First paragraph before edits.",
    "",
    "    indented_code_line()",
    "    second_line()",
    "",
    "<!-- keep this operator comment -->",
    "",
    "Final paragraph.",
  ].join("\n");

  const check = checkVisualEditorFidelity(withIndentedAndHtml);
  assert.equal(check.safeForVisual, true);
  assert.equal(check.preservedRawBlocks, 1);
  assert.equal(check.roundTripped, withIndentedAndHtml);

  // Simulate editing only the first paragraph inside the TipTap document.
  const editedDoc = structuredClone(check.doc);
  const firstPara = editedDoc.content.find(node => node.type === "paragraph");
  firstPara.content = [{ type: "text", text: "First paragraph after small typo fix." }];
  const saved = serializeDocToMarkdown(editedDoc);

  assert.ok(saved.includes("First paragraph after small typo fix."));
  assert.ok(saved.includes("    indented_code_line()\n    second_line()"));
  assert.ok(saved.includes("<!-- keep this operator comment -->"));
  assert.ok(saved.includes("Final paragraph."));
});

test("fidelity guard trips and opens Raw Markdown for non-canonical syntax that would rewrite (C01)", () => {
  const nonCanonicalCases = [
    { name: "inline-image", body: "Architecture:\n\n![diagram](arch.png)" },
    { name: "reference-link", body: "See [Release Docs][ref].\n\n[ref]: https://example.test/release" },
    { name: "underscore-emphasis", body: "Use _underscore italic_ and __underscore bold__." },
    { name: "escaped-asterisks", body: "Keep \\*literal asterisks\\* untouched." },
    { name: "setext-heading", body: "Legacy Title\n============" },
    { name: "asterisk-bullets", body: "* First item\n* Second item" },
    { name: "two-space-hard-break", body: "First line  \nSecond line" },
    { name: "custom-table-spacing", body: "|A|B|\n|-|-|\n|1|2|" },
  ];

  for (const item of nonCanonicalCases) {
    const check = checkVisualEditorFidelity(item.body);
    assert.equal(
      check.safeForVisual,
      false,
      `Expected fidelity guard to trip for non-canonical case "${item.name}"`,
    );
    assert.ok(check.reason.length > 0);
  }
});

test("codec never creates or serializes link marks with unsafe URL schemes (C03)", () => {
  const payloads = [
    "[Click](javascript:alert(1))",
    "[Click](vbscript:msgbox(1))",
    "[Click](data:text/html,<script>alert(1)</script>)",
    "[Click](//evil.example/phish)",
  ];

  for (const md of payloads) {
    const doc = parseMarkdownToDoc(md);
    const json = JSON.stringify(doc);
    assert.ok(!json.includes('"type":"link"'), `Unsafe link mark leaked for ${md}: ${json}`);
  }

  // Even a manually constructed TipTap doc with an unsafe link mark drops the link on serialize.
  const hostileDoc = {
    type: "doc",
    content: [
      {
        type: "paragraph",
        content: [
          {
            type: "text",
            text: "Click me",
            marks: [{ type: "link", attrs: { href: "javascript:alert(1)", title: null } }],
          },
        ],
      },
    ],
  };
  assert.equal(serializeDocToMarkdown(hostileDoc), "Click me");
});

test("Mermaid stored Markdown preserves leading directives untouched in codec round-trip (C04)", () => {
  const md = [
    "```mermaid",
    "%%{init: {'theme': 'dark'}}%%",
    "flowchart TD",
    "  A[Click here] --> B[href info]",
    "```",
  ].join("\n");
  const check = checkVisualEditorFidelity(md);
  assert.equal(check.safeForVisual, true);
  assert.equal(check.roundTripped, md);
});

test("nested lists, formatted callout titles, empty docs, and deep nesting handle edges cleanly", () => {
  const nestedAndCallout = [
    "> [!NOTE] **Important** Title",
    "> Body stays completely intact.",
    "",
    "- Parent item",
    "  - Child item one",
    "  - Child item two",
    "- Second parent",
  ].join("\n");
  const check = checkVisualEditorFidelity(nestedAndCallout);
  assert.equal(check.safeForVisual, true, `Unexpected diff:\n${check.roundTripped}`);
  assert.equal(check.roundTripped, nestedAndCallout);

  assert.equal(checkVisualEditorFidelity("").safeForVisual, true);
  assert.equal(serializeDocToMarkdown(parseMarkdownToDoc("")), "");

  // 25 nested blockquotes (beyond CommonMark default 20) round-trip cleanly;
  // nesting past MARKDOWN_MAX_NESTING (100) never throws and trips the fidelity guard.
  const nested25 = `${"> ".repeat(25)}leaf text`;
  const check25 = checkVisualEditorFidelity(nested25);
  assert.equal(check25.safeForVisual, true);
  assert.ok(JSON.stringify(check25.doc).includes("leaf text"));

  const deepQuotes = `${"> ".repeat(130)}leaf text`;
  const deepCheck = checkVisualEditorFidelity(deepQuotes);
  assert.equal(deepCheck.safeForVisual, false);
});
