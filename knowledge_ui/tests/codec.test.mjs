import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import assert from "node:assert/strict";

import {
  CodecSerializationError,
  checkVisualEditorFidelity,
  lineDiff,
  parseMarkdownToDoc,
  serializeDocChecked,
  serializeDocToMarkdown,
} from "../src/markdown/index.mjs";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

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

test("unmodeled block constructs survive visual edits untouched via opaque rawMarkdownBlock (C01, F8)", () => {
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
  assert.equal(check.preservedRawBlocks, 2);
  assert.equal(check.roundTripped, withIndentedAndHtml);

  // Simulate editing only the first paragraph inside the TipTap document.
  const editedDoc = structuredClone(check.doc);
  const firstPara = editedDoc.content.find(node => node.type === "paragraph");
  firstPara.content = [{ type: "text", text: "First paragraph after small typo fix." }];
  const checked = serializeDocChecked(editedDoc, check.sourceMap);
  assert.equal(checked.ok, true, checked.error);

  const expected = [
    "# Runbook",
    "",
    "First paragraph after small typo fix.",
    "",
    "    indented_code_line()",
    "    second_line()",
    "",
    "<!-- keep this operator comment -->",
    "",
    "Final paragraph.",
  ].join("\n");
  assert.equal(checked.markdown, expected);
});

test("jagged tables and inline raw HTML or comments stay opaque raw blocks and never drop cells or escape tags (F8)", () => {
  // 1. Standalone jagged table and standalone raw HTML paragraph route to Raw Markdown.
  const standaloneJagged = "| a | b |\n| --- | --- |\n| 1 | 2 | 3 |";
  const jaggedOnly = checkVisualEditorFidelity(standaloneJagged);
  assert.equal(jaggedOnly.safeForVisual, false);
  assert.ok(jaggedOnly.unmodeledConstructs.includes("jagged table"));

  const standaloneInlineHtml = "Keep <!-- operator note --> and <div>box</div> intact.";
  const htmlOnly = checkVisualEditorFidelity(standaloneInlineHtml);
  assert.equal(htmlOnly.safeForVisual, false);
  assert.ok(htmlOnly.unmodeledConstructs.includes("raw HTML"));

  // 2. Mixed document isolates the jagged table and raw-HTML paragraph as rawMarkdownBlock
  //    so editing another paragraph preserves both byte-for-byte without dropping cell 3 or escaping `<`.
  const mixed = [
    "Intro paragraph.",
    "",
    "| a | b |",
    "| --- | --- |",
    "| 1 | 2 | 3 |",
    "",
    "Keep <!-- operator note --> and <div>box</div> intact.",
    "",
    "Closing paragraph.",
  ].join("\n");
  const check = checkVisualEditorFidelity(mixed);
  assert.equal(check.safeForVisual, true);
  assert.equal(check.visualBlocks, 2);
  assert.equal(check.preservedRawBlocks, 2);
  assert.equal(check.doc.content[1].type, "rawMarkdownBlock");
  assert.equal(check.doc.content[2].type, "rawMarkdownBlock");
  assert.equal(check.roundTripped, mixed);

  const edited = structuredClone(check.doc);
  edited.content[0].content = [{ type: "text", text: "Updated intro paragraph." }];
  const saved = serializeDocChecked(edited, check.sourceMap);
  assert.equal(saved.ok, true, saved.error);
  assert.equal(
    saved.markdown,
    mixed.replace("Intro paragraph.", "Updated intro paragraph."),
  );
});

test("fidelity guard trips to Raw Markdown for cross-block or 100%-raw pages and isolates single unmodeled blocks (C01, C56, C61)", () => {
  const rawModeCases = [
    { name: "reference-link", body: "See [Release Docs][ref].\n\n[ref]: https://example.test/release" },
    { name: "inline-image-only", body: "![diagram](arch.png)" },
    { name: "empty-link-only", body: "[the runbook]()" },
    { name: "unsafe-data-link-only", body: "[payload](data:image/png;base64,iVBORw0KGgo=)" },
    { name: "indented-code-only", body: "    indented_code()" },
    { name: "deeply-nested-only", body: `${"> ".repeat(130)}leaf text` },
    { name: "mixed-line-endings", body: "Line one\r\n\nLine two\n" },
  ];

  for (const item of rawModeCases) {
    const check = checkVisualEditorFidelity(item.body);
    assert.equal(
      check.safeForVisual,
      false,
      `Expected fidelity guard to trip for "${item.name}"`,
    );
    assert.ok(check.reason.length > 0);
  }

  // A page mixing normal blocks with an inline image or empty/unsafe link opens in Visual mode
  // with only the unmodeled block isolated verbatim as rawMarkdownBlock (C61).
  const mixedPage = "Architecture:\n\n![diagram](arch.png)\n\nSee [draft]() later.\n\nNext paragraph.";
  const mixedCheck = checkVisualEditorFidelity(mixedPage);
  assert.equal(mixedCheck.safeForVisual, true);
  assert.equal(mixedCheck.visualBlocks, 2);
  assert.equal(mixedCheck.preservedRawBlocks, 2);
  assert.equal(mixedCheck.doc.content[1].type, "rawMarkdownBlock");
  assert.equal(mixedCheck.doc.content[2].type, "rawMarkdownBlock");
  assert.equal(serializeDocToMarkdown(mixedCheck.doc, mixedCheck.sourceMap), mixedPage);

  // Editing only the first paragraph preserves the raw blocks and final paragraph byte-for-byte.
  const edited = structuredClone(mixedCheck.doc);
  edited.content[0].content = [{ type: "text", text: "System Architecture:" }];
  const checkedEdit = serializeDocChecked(edited, mixedCheck.sourceMap);
  assert.equal(checkedEdit.ok, true, checkedEdit.error);
  assert.equal(
    checkedEdit.markdown,
    "System Architecture:\n\n![diagram](arch.png)\n\nSee [draft]() later.\n\nNext paragraph.",
  );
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

test("editor-produced documents serialize and parse back faithfully without silent corruption (C55)", () => {
  const p = (...content) => ({ type: "paragraph", content });
  const t = (text, ...marks) => (
    marks.length
      ? { type: "text", text, marks: marks.map(m => (typeof m === "string" ? { type: m } : m)) }
      : { type: "text", text }
  );
  const doc = (...content) => ({ type: "doc", content });

  const roundTripCases = [
    ["plain asterisks", doc(p(t("x = a*b + c*d")))],
    ["plain underscores", doc(p(t("Edit __init__ and _private_ names and snake_case")))],
    ["plain backticks", doc(p(t("Type `ls` in the shell")))],
    ["plain double brackets", doc(p(t("Arrays look like [[1, 2]] here")))],
    ["plain dollar math", doc(p(t("Cost is $x$ per unit")))],
    ["plain link syntax", doc(p(t("See [docs](https://example.test) literally")))],
    ["split link syntax across bold", doc(p(t("["), t("bold", "bold"), t("](https://example.test)")))],
    ["plain backslashes", doc(p(t("Path C:\\*.txt and \\[x\\]")))],
    ["line starting with #", doc(p(t("# not a heading")))],
    ["line starting with >", doc(p(t("> quoted reply")))],
    ["line starting with 1)", doc(p(t("1) first point")))],
    ["line starting with +", doc(p(t("+ plus item")))],
    ["paragraph that is ---", doc(p(t("above")), p(t("---")))],
    ["paragraph starting with [^1]:", doc(p(t("[^1]: typed text")))],
    ["HTML tag and entity text", doc(p(t("Use <div> and &amp; here")))],
    ["autolink text", doc(p(t("Literal <https://example.test> address")))],
    ["soft newline then list marker", doc(p(t("line one\n- looks like a list")))],
    ["bold trailing space", doc(p(t("word ", "bold"), t("next")))],
    ["bold leading space", doc(p(t("a"), t(" word", "bold")))],
    ["bold containing italic", doc(p(t("bold ", "bold"), t("both", "bold", "italic"), t(" more", "bold")))],
    ["bold containing code", doc(p(t("Run ", "bold"), t("pytest", "bold", "code"), t(" first", "bold")))],
    ["link with partly bold text", doc(p(
      t("see ", { type: "link", attrs: { href: "https://example.test/", title: null } }),
      t("this", "bold", { type: "link", attrs: { href: "https://example.test/", title: null } }),
    ))],
    ["nested italic to bold+italic", doc(p(t("a", "italic"), t("b", "bold", "italic")))],
    ["nested bold to bold+italic", doc(p(t("a", "bold"), t("b", "bold", "italic")))],
    ["nested bold+italic to bold", doc(p(t("a", "bold", "italic"), t("b", "bold")))],
    ["link with paren in href", doc(p(t("wiki", { type: "link", attrs: { href: "https://example.test/a_(b", title: null } })))],
    ["link with space in href", doc(p(t("file", { type: "link", attrs: { href: "/files/my file.pdf", title: null } })))],
    ["link text with bracket", doc(p(t("a ] b", { type: "link", attrs: { href: "https://example.test/", title: null } })))],
    ["empty paragraph between paragraphs", doc(p(t("one")), { type: "paragraph" }, p(t("two")))],
    ["trailing empty paragraph", doc(p(t("one")), { type: "paragraph" })],
    ["empty task item", doc({
      type: "taskList",
      attrs: { tight: true },
      content: [
        { type: "taskItem", attrs: { checked: true }, content: [p(t("done"))] },
        { type: "taskItem", attrs: { checked: false }, content: [{ type: "paragraph" }] },
      ],
    })],
    ["empty bullet item", doc({
      type: "bulletList",
      attrs: { tight: true },
      content: [
        { type: "listItem", content: [p(t("one"))] },
        { type: "listItem", content: [{ type: "paragraph" }] },
      ],
    })],
    ["empty heading", doc({ type: "heading", attrs: { level: 2 } }, p(t("text")))],
    ["heading ending in #", doc({ type: "heading", attrs: { level: 2 }, content: [t("About C#")] })],
    ["code block info with space", doc({ type: "codeBlock", attrs: { language: "python title" }, content: [t("a")] })],
    ["inline math leading space", doc(p(t("x "), { type: "mathInline", attrs: { tex: " a+b" } }))],
    ["inline math containing $", doc(p({ type: "mathInline", attrs: { tex: "\\text{cost } $5" } }))],
    ["table wikilink pipeEscaped false", doc({
      type: "table",
      content: [
        { type: "tableRow", content: [{ type: "tableHeader", attrs: { align: null }, content: [p(t("A"))] }, { type: "tableHeader", attrs: { align: null }, content: [p(t("B"))] }] },
        { type: "tableRow", content: [{ type: "tableCell", attrs: { align: null }, content: [p({ type: "wikilink", attrs: { target: "home", label: "Home page", pipeEscaped: false } })] }, { type: "tableCell", attrs: { align: null }, content: [p(t("x"))] }] },
      ],
    })],
    ["table cell hardBreak", doc({
      type: "table",
      content: [
        { type: "tableRow", content: [{ type: "tableHeader", attrs: { align: null }, content: [p(t("A"))] }] },
        { type: "tableRow", content: [{ type: "tableCell", attrs: { align: null }, content: [p(t("a"), { type: "hardBreak" }, t("b"))] }] },
      ],
    })],
    ["table cell two paragraphs", doc({
      type: "table",
      content: [
        { type: "tableRow", content: [{ type: "tableHeader", attrs: { align: null }, content: [p(t("A"))] }] },
        { type: "tableRow", content: [{ type: "tableCell", attrs: { align: null }, content: [p(t("first")), p(t("second"))] }] },
      ],
    })],
    ["tight list paragraph then code", doc({
      type: "bulletList",
      attrs: { tight: true },
      content: [{ type: "listItem", content: [p(t("step")), { type: "codeBlock", attrs: { language: "sh" }, content: [t("ls")] }] }],
    })],
    ["two consecutive bullet lists", doc(
      { type: "bulletList", attrs: { tight: true }, content: [{ type: "listItem", content: [p(t("one"))] }] },
      { type: "bulletList", attrs: { tight: true }, content: [{ type: "listItem", content: [p(t("two"))] }] },
    )],
    ["bullet list then task list", doc(
      { type: "bulletList", attrs: { tight: true }, content: [{ type: "listItem", content: [p(t("one"))] }] },
      { type: "taskList", attrs: { tight: true }, content: [{ type: "taskItem", attrs: { checked: false }, content: [p(t("two"))] }] },
    )],
  ];

  for (const [name, d] of roundTripCases) {
    const checked = serializeDocChecked(d);
    assert.equal(checked.ok, true, `serializeDocChecked failed for "${name}": ${checked.error}\nmd=${checked.markdown}`);
    const fidelity = checkVisualEditorFidelity(checked.markdown);
    assert.equal(fidelity.safeForVisual, true, `Saved Markdown failed visual fidelity for "${name}": ${fidelity.reason}\nmd=${checked.markdown}`);
  }

  // Word-spaced overlapping italic/bold re-opens bold cleanly after moving the space outside.
  assert.equal(
    serializeDocToMarkdown(doc(p(t("hello ", "italic"), t("world", "bold", "italic"), t(" now", "bold")))),
    "*hello **world*** **now**",
  );
  // Intraword non-nested overlapping italic/bold cannot be represented cleanly in CommonMark and is caught at save time.
  const overlappingChecked = serializeDocChecked(doc(p(t("a", "italic"), t("b", "bold", "italic"), t("c", "bold"))));
  assert.equal(overlappingChecked.ok, false);
  assert.equal(overlappingChecked.code, "ROUND_TRIP_MISMATCH");

  // Spot-check key outputs directly so no regression hides behind normalization.
  assert.equal(serializeDocToMarkdown(doc(p(t("word ", "bold"), t("next")))), "**word** next");
  assert.equal(serializeDocToMarkdown(doc(p(t("Run ", "bold"), t("pytest", "bold", "code"), t(" first", "bold")))), "**Run `pytest` first**");
  assert.equal(serializeDocToMarkdown(doc(p(t("bold ", "bold"), t("both", "bold", "italic"), t(" more", "bold")))), "**bold *both* more**");
  assert.equal(
    serializeDocToMarkdown(doc({
      type: "table",
      content: [
        { type: "tableRow", content: [{ type: "tableHeader", attrs: { align: null }, content: [p(t("A"))] }] },
        { type: "tableRow", content: [{ type: "tableCell", attrs: { align: null }, content: [p(t("first")), p(t("second"))] }] },
      ],
    })),
    "| A |\n| --- |\n| first second |",
  );
});

test("unknown nodes, unknown marks, invalid wikilinks, and $x$2 fail loudly instead of dropping data (C55)", () => {
  const failingDocs = [
    ["unknown block", { type: "doc", content: [{ type: "unknownBlock", content: [{ type: "paragraph", content: [{ type: "text", text: "lost text" }] }] }] }, "UNSUPPORTED_BLOCK_NODE"],
    ["unknown inline", { type: "doc", content: [{ type: "paragraph", content: [{ type: "text", text: "hi " }, { type: "mention", attrs: { id: "u1" } }] }] }, "UNSUPPORTED_INLINE_NODE"],
    ["unknown mark", { type: "doc", content: [{ type: "paragraph", content: [{ type: "text", text: "under", marks: [{ type: "underline" }] }] }] }, "UNSUPPORTED_MARK"],
    ["wikilink label with ]", { type: "doc", content: [{ type: "paragraph", content: [{ type: "wikilink", attrs: { target: "home", label: "a]b" } }] }] }, "INVALID_WIKILINK"],
    ["inline math followed by digit", { type: "doc", content: [{ type: "paragraph", content: [{ type: "mathInline", attrs: { tex: "x" } }, { type: "text", text: "2 items" }] }] }, "INLINE_MATH_FOLLOWED_BY_DIGIT"],
    ["table cell with list", {
      type: "doc",
      content: [{
        type: "table",
        content: [{
          type: "tableRow",
          content: [{
            type: "tableHeader",
            attrs: { align: null },
            content: [{ type: "bulletList", content: [{ type: "listItem", content: [{ type: "paragraph", content: [{ type: "text", text: "x" }] }] }] }],
          }],
        }],
      }],
    }, "UNSUPPORTED_TABLE_CELL_BLOCK"],
  ];

  for (const [name, d, expectedCode] of failingDocs) {
    assert.throws(
      () => serializeDocToMarkdown(d),
      err => err instanceof CodecSerializationError && err.code === expectedCode,
      `Expected CodecSerializationError(${expectedCode}) for "${name}"`,
    );
    const checked = serializeDocChecked(d);
    assert.equal(checked.ok, false, `Expected serializeDocChecked to reject "${name}"`);
    assert.equal(checked.code, expectedCode);
  }
});

test("per-block source preservation keeps CRLF line endings and untouched layout byte-for-byte on single-block edits (C56)", () => {
  const crlfPage = [
    "# Release Notes",
    "- First item directly under heading",
    "- Second item",
    "",
    "",
    "| Service    | Owner   |",
    "|------------|---------|",
    "| Gateway    | Ops     |",
    "",
    "Paragraph to edit here.",
    "",
  ].join("\r\n");

  const check = checkVisualEditorFidelity(crlfPage);
  assert.equal(check.safeForVisual, true);
  assert.equal(check.lineEnding, "\r\n");

  // Unmodified save produces 0 diff lines and preserves CRLF byte-for-byte.
  const untouched = serializeDocToMarkdown(check.doc, check.sourceMap);
  assert.equal(untouched, crlfPage);
  assert.equal(lineDiff(crlfPage, untouched).every(row => row.kind === "same"), true);

  // Editing only the final paragraph changes only that line while keeping CRLF, tight list, extra blank line, and padded table intact.
  const edited = structuredClone(check.doc);
  const lastPara = edited.content[edited.content.length - 1];
  lastPara.content = [{ type: "text", text: "Paragraph edited once." }];
  const saved = serializeDocToMarkdown(edited, check.sourceMap);
  const expected = crlfPage.replace("Paragraph to edit here.", "Paragraph edited once.");
  assert.equal(saved, expected);
  const changedRows = lineDiff(crlfPage, saved).filter(row => row.kind !== "same");
  assert.equal(changedRows.length, 2, "Only 1 removed + 1 added line should appear in the diff");
});

test("everyday Markdown constructs open as editable blocks and repo Markdown files meet page and block floors (C56, C61)", () => {
  // Everyday constructs (from C56/C61): assert the construct's own block type directly, not just page safety.
  const everydayConstructs = [
    ["list under heading", "# Title\n- item one\n- item two", 1, "bulletList"],
    ["two blank lines", "# Title\n\n\nSecond paragraph.", 1, "paragraph"],
    ["leading blank line", "\n# Title\n\nBody text.", 1, "paragraph"],
    ["padded table", "# Data\n\n| Name    | Value |\n| ------- | ----- |\n| alpha   | 1     |", 1, "table"],
    ["compact table divider", "# Data\n\n| A | B |\n|---|---|\n| 1 | 2 |", 1, "table"],
    ["table with alignment", "# Data\n\n| A | B |\n|:--|--:|\n| 1 | 2 |", 1, "table"],
    ["bold over line break", "# Note\n\n**bold across\ntwo lines** here.", 1, "paragraph"],
    ["bold with code", "# Note\n\n**Run `pytest` now**.", 1, "paragraph"],
    ["bold link", "# Note\n\n**[Docs](https://example.test)**.", 1, "paragraph"],
    ["link with bold", "# Note\n\n[See **Docs**](https://example.test).", 1, "paragraph"],
    ["ordered 1. repeated", "# Steps\n\n1. First\n1. Second", 1, "orderedList"],
    ["4-space nested list", "# Nested\n\n- Parent\n    - Child", 1, "bulletList"],
    ["nested task list", "# Tasks\n\n- [ ] parent\n  - [ ] child\n  - [x] done", 1, "taskList"],
    ["task with sub-bullets", "# Tasks\n\n- [x] parent\n  - note", 1, "taskList"],
    ["list item with code block", "# L\n\n1. Run:\n\n   ```sh\n   ls\n   ```\n2. Done", 1, "orderedList"],
    ["heading then text", "# Heading\nParagraph immediately below.", 1, "paragraph"],
    ["angle-bracket href", "# Link\n\n[Spec](<https://example.test/a_(b>).", 1, "paragraph"],
    ["HTML entity", "# Entities\n\nCopyright &copy; 2026.", 1, "paragraph"],
    ["tilde fence", "# Code\n\n~~~python\nprint(1)\n~~~", 1, "codeBlock"],
    ["fence with extra info", "# Code\n\n```python title=\"demo.py\"\nprint(1)\n```", 1, "codeBlock"],
    ["underscore emphasis", "# Style\n\nUse _italic_ and __bold__.", 1, "paragraph"],
    ["escaped underscore", "# Style\n\nKeep \\_literal\\_ text.", 1, "paragraph"],
    ["lowercase callout", "# Alert\n\n> [!note]\n> Lowercase header.", 1, "callout"],
    ["two-space hard break", "# N\n\nline one  \nline two", 1, "paragraph"],
    ["setext heading", "Title\n=====\n\nBody.", 0, "heading"],
    ["asterisk hr", "# Split\n\n***\n\nAfter.", 1, "horizontalRule"],
    ["closing hashes heading", "# Title #\n\nBody.", 0, "heading"],
    ["asterisk bullet list", "# Bullets\n\n* First\n* Second", 1, "bulletList"],
    ["nested blockquote", "# N\n\n> a\n> > b", 1, "blockquote"],
    // Unmodeled constructs stay isolated as rawMarkdownBlock.
    ["inline image", "# Diagram\n\n![arch](arch.png)", 1, "rawMarkdownBlock"],
    ["indented code", "# Code\n\n    indented()", 1, "rawMarkdownBlock"],
    ["YAML front matter", "---\ntitle: X\ntags: [a]\n---\n\n# Heading\n\nBody.", 0, "rawMarkdownBlock"],
  ];

  for (const [name, body, blockIndex, expectedType] of everydayConstructs) {
    const check = checkVisualEditorFidelity(body);
    assert.equal(check.safeForVisual, true, `Expected "${name}" to open in visual mode: ${check.reason}`);
    assert.equal(
      check.doc.content[blockIndex]?.type,
      expectedType,
      `Expected block ${blockIndex} of "${name}" to be "${expectedType}", got "${check.doc.content[blockIndex]?.type}"`,
    );
    assert.equal(
      serializeDocToMarkdown(check.doc, check.sourceMap),
      body,
      `Byte-for-byte preservation failed for construct "${name}"`,
    );
  }

  // Editing an editable padded table rewrites only that table while keeping sibling blocks verbatim.
  const paddedTablePage = "# Data\n\n| Name    | Value |\n| ------- | ----- |\n| alpha   | 1     |\n\nFooter  \nline.";
  const tableCheck = checkVisualEditorFidelity(paddedTablePage);
  assert.equal(tableCheck.doc.content[1].type, "table");
  const editedTableDoc = structuredClone(tableCheck.doc);
  editedTableDoc.content[1].content[1].content[1].content[0].content = [{ type: "text", text: "2" }];
  const savedTable = serializeDocChecked(editedTableDoc, tableCheck.sourceMap);
  assert.equal(savedTable.ok, true, savedTable.error);
  assert.equal(savedTable.markdown, "# Data\n\n| Name | Value |\n| --- | --- |\n| alpha | 2 |\n\nFooter  \nline.");

  // Repository Markdown files regression floor: >= 95% of pages AND >= 98% of top-level blocks visually editable.
  const mdFiles = [];
  const walk = dir => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      if (ent.name === ".git" || ent.name === "node_modules" || ent.name === ".venv" || ent.name === "__pycache__") {
        continue;
      }
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walk(full);
      else if (ent.name.endsWith(".md")) mdFiles.push(full);
    }
  };
  walk(REPO_ROOT);
  assert.ok(mdFiles.length >= 20, `Expected repository Markdown files, found ${mdFiles.length}`);

  let repoVisual = 0;
  let totalBlocks = 0;
  let editableBlocks = 0;
  for (const filePath of mdFiles) {
    const content = fs.readFileSync(filePath, "utf8");
    const check = checkVisualEditorFidelity(content);
    if (check.safeForVisual) {
      repoVisual += 1;
      totalBlocks += check.visualBlocks + check.preservedRawBlocks;
      editableBlocks += check.visualBlocks;
      assert.equal(
        serializeDocToMarkdown(check.doc, check.sourceMap),
        content,
        `Exact preservation failed on ${path.relative(REPO_ROOT, filePath)}`,
      );
    }
  }
  const pageRatio = repoVisual / mdFiles.length;
  assert.ok(
    pageRatio >= 0.95,
    `Expected >= 95% of repo Markdown files to open in visual mode, got ${repoVisual}/${mdFiles.length}`,
  );
  const blockRatio = editableBlocks / Math.max(1, totalBlocks);
  assert.ok(
    blockRatio >= 0.98,
    `Expected >= 98% of top-level blocks in visual repo files to be editable, got ${editableBlocks}/${totalBlocks}`,
  );
});

test("source-map structural edits preserve valid block boundaries across insertions, deletions, moves, splits, and type changes (C59)", () => {
  const p = text => ({ type: "paragraph", content: [{ type: "text", text }] });
  const page = "# Title\n\nFirst paragraph.\n\n- one\n- two\n\nLast paragraph.\n";

  const scenarios = [
    ["insert paragraph above first block", page, d => d.content.unshift(p("Intro line.")), "Intro line.\n\n# Title\n\nFirst paragraph.\n\n- one\n- two\n\nLast paragraph.\n"],
    ["insert heading above first block", page, d => d.content.unshift({ type: "heading", attrs: { level: 1 }, content: [{ type: "text", text: "New title" }] }), "# New title\n\n# Title\n\nFirst paragraph.\n\n- one\n- two\n\nLast paragraph.\n"],
    ["insert above first block with leading blank lines", "\n\n# Title\n\nBody.\n", d => d.content.unshift(p("Intro.")), "Intro.\n\n# Title\n\nBody.\n"],
    ["insert paragraph in middle", page, d => d.content.splice(2, 0, p("Inserted.")), "# Title\n\nFirst paragraph.\n\nInserted.\n\n- one\n- two\n\nLast paragraph.\n"],
    ["insert paragraph at end", page, d => d.content.push(p("Appendix.")), "# Title\n\nFirst paragraph.\n\n- one\n- two\n\nLast paragraph.\n\nAppendix.\n"],
    ["delete first block", page, d => d.content.shift(), "First paragraph.\n\n- one\n- two\n\nLast paragraph.\n"],
    ["delete last block", page, d => d.content.pop(), "# Title\n\nFirst paragraph.\n\n- one\n- two\n"],
    ["move first block to end", page, d => d.content.push(d.content.shift()), "First paragraph.\n\n- one\n- two\n\nLast paragraph.\n\n# Title\n"],
    ["duplicate first block", page, d => d.content.unshift(structuredClone(d.content[0])), "# Title\n\n# Title\n\nFirst paragraph.\n\n- one\n- two\n\nLast paragraph.\n"],
    ["split first block", page, d => { const h2 = structuredClone(d.content[0]); d.content[0].content = [{ type: "text", text: "Ti" }]; h2.content = [{ type: "text", text: "tle" }]; d.content.splice(1, 0, h2); }, "# Ti\n\n# tle\n\nFirst paragraph.\n\n- one\n- two\n\nLast paragraph.\n"],
    ["heading directly above rule turned into paragraph", "# Title\n---\n\nBody.\n", d => { d.content[0] = { type: "paragraph", attrs: { sourceBlockId: d.content[0].attrs.sourceBlockId }, content: d.content[0].content }; }, "Title\n\n---\n\nBody.\n"],
    ["heading directly above indented code turned into paragraph", "# Title\n    code\n\nBody.\n", d => { d.content[0] = { type: "paragraph", attrs: { sourceBlockId: d.content[0].attrs.sourceBlockId }, content: d.content[0].content }; }, "Title\n\n    code\n\nBody.\n"],
    ["tight list under paragraph changed to ordered start=2", "Steps:\n- one\n- two\n", d => { d.content[1] = { type: "orderedList", attrs: { start: 2, tight: true, sourceBlockId: d.content[1].attrs.sourceBlockId }, content: d.content[1].content }; }, "Steps:\n\n2. one\n3. two\n"],
  ];

  for (const [name, src, mutate, expected] of scenarios) {
    const g = checkVisualEditorFidelity(src);
    assert.equal(g.safeForVisual, true, `Setup failed for "${name}"`);
    const edited = structuredClone(g.doc);
    mutate(edited);
    const checked = serializeDocChecked(edited, g.sourceMap);
    assert.equal(checked.ok, true, `serializeDocChecked failed for "${name}": ${checked.error}`);
    assert.equal(checked.markdown, expected, `Unexpected Markdown for "${name}"`);
  }
});

test("save check handles edge spaces, TipTap defaults, tricky escapes, link normalization, table errors, and never throws (C60)", () => {
  const p = (...content) => ({ type: "paragraph", content });
  const t = (text, ...marks) => (
    marks.length
      ? { type: "text", text, marks: marks.map(m => (typeof m === "string" ? { type: m } : m)) }
      : { type: "text", text }
  );
  const doc = (...content) => ({ type: "doc", content });

  const mustPass = [
    ["trailing space in paragraph", doc(p(t("First paragraph. More ")))],
    ["leading space in paragraph", doc(p(t(" Hello world")))],
    ["split paragraph with trailing space", doc(p(t("First ")), p(t("paragraph.")))],
    ["heading trailing space", doc({ type: "heading", attrs: { level: 2 }, content: [t("Title ")] })],
    ["list item trailing space", doc({ type: "bulletList", attrs: { tight: true }, content: [{ type: "listItem", content: [p(t("item "))] }] })],
    ["table cell trailing space", doc({ type: "table", content: [{ type: "tableRow", content: [{ type: "tableHeader", attrs: { align: null, colspan: 1, rowspan: 1, colwidth: null }, content: [p(t("A "))] }] }, { type: "tableRow", content: [{ type: "tableCell", attrs: { align: null, colspan: 1, rowspan: 1, colwidth: null }, content: [p(t("val "))] }] }] })],
    ["trailing hardBreak dropped", doc(p(t("First paragraph."), { type: "hardBreak" }))],
    ["space after hardBreak", doc(p(t("line"), { type: "hardBreak" }, t(" next")))],
    ["hardBreak-only paragraph", doc(p({ type: "hardBreak" }))],
    ["nested task list", doc({ type: "taskList", attrs: { tight: true }, content: [{ type: "taskItem", attrs: { checked: false }, content: [p(t("parent")), { type: "taskList", attrs: { tight: true }, content: [{ type: "taskItem", attrs: { checked: false }, content: [p(t("child"))] }] }] }] })],
    ["leading $$ not double-escaped", doc(p(t("$$ is two dollars")))],
    ["leading $$$ not double-escaped", doc(p(t("$$$ pricing")))],
    ["x[^2](y) not double-escaped", doc(p(t("x[^2](y)")))],
    ["[[a]( not double-escaped", doc(p(t("[[a](")))],
    ["[[a]() never crashes", doc(p(t("[[a]()")))],
    ["wow! before link does not become image", doc(p(t("wow!"), t("docs", { type: "link", attrs: { href: "https://example.test/", title: null } })))],
    ["tilde next to strikethrough", doc(p(t("~10", "strike")))],
    ["heading with hardBreak", doc({ type: "heading", attrs: { level: 2 }, content: [t("a"), { type: "hardBreak" }, t("b")] })],
    ["heading with newline", doc({ type: "heading", attrs: { level: 2 }, content: [t("a\nb")] })],
    ["TipTap orderedList with type:null", doc({ type: "orderedList", attrs: { start: 1, type: null, tight: true }, content: [{ type: "listItem", content: [p(t("one"))] }] })],
    ["TipTap codeBlock with language:null", doc({ type: "codeBlock", attrs: { language: null }, content: [t("x = 1")] })],
    ["TipTap link with target/rel/class", doc(p(t("docs", { type: "link", attrs: { href: "https://example.test/", target: "_blank", rel: "noopener noreferrer", class: null, title: null } })))],
    ["unicode/angle/backslash link hrefs", doc(p(t("u", { type: "link", attrs: { href: "https://example.test/ünï?q=a\\b<c>", title: null } })))],
    ["overlapping bold+strike space boundary", doc(p(t("tests ", "strike"), t("done? ", "italic", "strike"), t("API", "italic")))],
  ];

  for (const [name, d] of mustPass) {
    const r = serializeDocChecked(d);
    assert.equal(r.ok, true, `Expected "${name}" to pass serializeDocChecked: ${r.code} ${r.error}\nmd=${r.markdown}`);
  }

  // parseMarkdownToDoc never returns `__unsafe_link__` marks (C60).
  for (const md of ["[x]()", "[x](data:image/png;base64,iVBORw0KGgo=)", "[x](javascript:alert(1))"]) {
    const parsed = parseMarkdownToDoc(md);
    assert.ok(!JSON.stringify(parsed).includes("__unsafe_link__"), `Unexpected __unsafe_link__ in ${md}`);
  }

  // Table shape errors and multi-paragraph footnote fail cleanly with named codes (never silently dropping cells).
  const tableHeader = text => ({ type: "tableHeader", attrs: { align: null }, content: [p(t(text))] });
  const tableCell = (text, extra = {}) => ({ type: "tableCell", attrs: { align: null, ...extra }, content: [p(t(text))] });
  const mustReject = [
    ["ragged extra body cell", doc({ type: "table", content: [{ type: "tableRow", content: [tableHeader("A")] }, { type: "tableRow", content: [tableCell("1"), tableCell("LOST?")] }] }), "UNSUPPORTED_TABLE_SHAPE"],
    ["merged cell colspan", doc({ type: "table", content: [{ type: "tableRow", content: [{ type: "tableHeader", attrs: { align: null, colspan: 2 }, content: [p(t("A"))] }] }, { type: "tableRow", content: [tableCell("1"), tableCell("2")] }] }), "UNSUPPORTED_TABLE_SHAPE"],
    ["headerless table", doc({ type: "table", content: [{ type: "tableRow", content: [tableCell("a")] }, { type: "tableRow", content: [tableCell("b")] }] }), "UNSUPPORTED_TABLE_SHAPE"],
    ["header column in body", doc({ type: "table", content: [{ type: "tableRow", content: [tableHeader("A"), tableHeader("B")] }, { type: "tableRow", content: [tableHeader("C"), tableCell("D")] }] }), "UNSUPPORTED_TABLE_SHAPE"],
    ["multi-paragraph footnote", doc({ type: "footnoteDefinition", attrs: { id: "1" }, content: [p(t("one")), p(t("two"))] }), "UNSUPPORTED_FOOTNOTE_BLOCK"],
  ];

  for (const [name, d, expectedCode] of mustReject) {
    const r = serializeDocChecked(d);
    assert.equal(r.ok, false, `Expected "${name}" to be refused`);
    assert.equal(r.code, expectedCode, `Unexpected code for "${name}"`);
  }

  // Untouched snapshot survives TipTap-style key reordering, merged text nodes, and default attributes (C61).
  const multiLinePage = "# Title\n\nFirst line\nsecond line with **bold** and [docs](https://example.test/).\n\n1. one\n1. two\n";
  const g = checkVisualEditorFidelity(multiLinePage);
  const tiptapSimulated = {
    type: "doc",
    content: [
      g.doc.content[0],
      {
        type: "paragraph",
        attrs: { sourceBlockId: g.doc.content[1].attrs.sourceBlockId },
        content: [
          { type: "text", text: "First line\nsecond line with " },
          { marks: [{ type: "bold" }], type: "text", text: "bold" },
          { type: "text", text: " and " },
          { marks: [{ type: "link", attrs: { href: "https://example.test/", target: "_blank", rel: "noopener", class: null, title: null } }], type: "text", text: "docs" },
          { type: "text", text: "." },
        ],
      },
      {
        type: "orderedList",
        attrs: { start: 1, type: null, tight: true, sourceBlockId: g.doc.content[2].attrs.sourceBlockId },
        content: g.doc.content[2].content,
      },
    ],
  };
  const unmodified = serializeDocChecked(tiptapSimulated, g.sourceMap);
  assert.equal(unmodified.ok, true, unmodified.error);
  assert.equal(unmodified.markdown, multiLinePage);

  // ROUND_TRIP_MISMATCH names the first differing block and opening words cleanly without spurious spaces (C60, C67).
  const mismatch = serializeDocChecked(doc(p(t("First ok.")), p(t("e"), t(".g.", "bold"))));
  assert.equal(mismatch.ok, false);
  assert.equal(mismatch.code, "ROUND_TRIP_MISMATCH");
  assert.equal(mismatch.diffBlockIndex, 2);
  assert.ok(mismatch.error.includes("block 2"), mismatch.error);
  assert.ok(mismatch.error.includes('"e.g."'), mismatch.error);
});

test("save check handles formatted inline atoms, empty containers, loose-in-tight lists, unsupported links, and angle brackets (C64, C67)", () => {
  const p = (...content) => ({ type: "paragraph", content });
  const t = (text, ...marks) => (
    marks.length
      ? { type: "text", text, marks: marks.map(m => (typeof m === "string" ? { type: m } : m)) }
      : { type: "text", text }
  );
  const doc = (...content) => ({ type: "doc", content });
  const bold = [{ type: "bold" }];
  const italic = [{ type: "italic" }];
  const strike = [{ type: "strike" }];

  // C64.A: ProseMirror attaches marks to inline atoms when formatting a selection.
  const formattedInlineAtomCases = [
    ["bold over wikilink", doc(p(t("See ", "bold"), { type: "wikilink", attrs: { target: "roadmap", label: "roadmap" }, marks: bold }, t(" first.", "bold"))), "**See [[roadmap]] first.**"],
    ["italic over wikilink", doc(p(t("See ", "italic"), { type: "wikilink", attrs: { target: "roadmap", label: "roadmap" }, marks: italic }, t(" first.", "italic"))), "*See [[roadmap]] first.*"],
    ["strike over wikilink", doc(p(t("See ", "strike"), { type: "wikilink", attrs: { target: "roadmap", label: "roadmap" }, marks: strike }, t(" first.", "strike"))), "~~See [[roadmap]] first.~~"],
    ["bold over hardBreak", doc(p(t("Line one", "bold"), { type: "hardBreak", marks: bold }, t("line two", "bold"))), "**Line one\\\nline two**"],
    ["bold over mathInline", doc(p(t("Energy ", "bold"), { type: "mathInline", attrs: { tex: "E=mc^2" }, marks: bold }, t(" holds.", "bold"))), "**Energy $E=mc^2$ holds.**"],
    ["bold over footnoteRef", doc(p(t("Claim", "bold"), { type: "footnoteRef", attrs: { id: "1" }, marks: bold }, t(" stands.", "bold"))), "**Claim[^1] stands.**"],
    ["bold heading over wikilink", doc({ type: "heading", attrs: { level: 2 }, content: [t("About ", "bold"), { type: "wikilink", attrs: { target: "roadmap", label: "roadmap" }, marks: bold }] }), "## **About** [[roadmap]]"],
  ];
  for (const [name, d, expectedMd] of formattedInlineAtomCases) {
    const r = serializeDocChecked(d);
    assert.equal(r.ok, true, `Expected "${name}" to save cleanly: ${r.code} ${r.error}`);
    assert.equal(r.markdown, expectedMd, `Unexpected Markdown for "${name}"`);
  }

  // Unknown marks on inline atoms are still refused loudly.
  const badAtomMark = serializeDocChecked(doc(p({ type: "wikilink", attrs: { target: "roadmap", label: "roadmap" }, marks: [{ type: "underline" }] })));
  assert.equal(badAtomMark.ok, false);
  assert.equal(badAtomMark.code, "UNSUPPORTED_MARK");

  // C64.B: Empty containers and list tightness transitions save cleanly.
  const containerCases = [
    ["empty quote", doc({ type: "blockquote", content: [p()] }), ">"],
    ["empty callout", doc({ type: "callout", attrs: { calloutType: "note", title: "" }, content: [p()] }), "> [!NOTE]"],
    ["empty list item with sub-items", doc({ type: "bulletList", attrs: { tight: true }, content: [{ type: "listItem", content: [p(), { type: "bulletList", attrs: { tight: true }, content: [{ type: "listItem", content: [p(t("sub"))] }] }] }] }), "-\n  - sub"],
    ["empty task item with sub-items", doc({ type: "taskList", attrs: { tight: true }, content: [{ type: "taskItem", attrs: { checked: false }, content: [p(), { type: "bulletList", attrs: { tight: true }, content: [{ type: "listItem", content: [p(t("sub"))] }] }] }] }), "- [ ]\n  - sub"],
    ["tight list with two-paragraph item", doc({ type: "bulletList", attrs: { tight: true }, content: [{ type: "listItem", content: [p(t("a")), p(t("b"))] }, { type: "listItem", content: [p(t("c"))] }] }), "- a\n\n  b\n\n- c"],
    ["single-item loose list", doc({ type: "bulletList", attrs: { tight: false }, content: [{ type: "listItem", content: [p(t("only"))] }] }), "- only"],
  ];
  for (const [name, d, expectedMd] of containerCases) {
    const r = serializeDocChecked(d);
    assert.equal(r.ok, true, `Expected "${name}" to save cleanly: ${r.code} ${r.error}`);
    assert.equal(r.markdown, expectedMd, `Unexpected Markdown for "${name}"`);
  }

  // C64.C: Unsupported non-empty link addresses are refused with UNSUPPORTED_LINK_ADDRESS; empty stays quiet.
  for (const href of [
    "ftp://example.test/f.zip",
    "tel:+15550100",
    "obsidian://open?vault=x",
    "//example.test/page",
    "javascript:alert(1)",
  ]) {
    const r = serializeDocChecked(doc(p(t("First ok.")), p(t("click", { type: "link", attrs: { href } }))));
    assert.equal(r.ok, false, `Expected unsupported link "${href}" to be refused`);
    assert.equal(r.code, "UNSUPPORTED_LINK_ADDRESS");
    assert.equal(r.diffBlockIndex, 2);
    assert.ok(r.error.includes(href), r.error);
    assert.ok(r.error.includes("block 2"), r.error);
  }
  const emptyLink = serializeDocChecked(doc(p(t("plain", { type: "link", attrs: { href: "" } }))));
  assert.equal(emptyLink.ok, true, emptyLink.error);
  assert.equal(emptyLink.markdown, "plain");

  // C67.1: YAML front matter stays preserved verbatim while content below it is edited.
  const fmPage = "---\ntitle: X\ntags: [a]\n---\n\n# Heading\n\nOriginal body.\n";
  const fmCheck = checkVisualEditorFidelity(fmPage);
  assert.equal(fmCheck.safeForVisual, true);
  assert.equal(fmCheck.doc.content[0].type, "rawMarkdownBlock");
  const fmEdited = structuredClone(fmCheck.doc);
  fmEdited.content[2].content = [t("Updated body.")];
  const fmSaved = serializeDocChecked(fmEdited, fmCheck.sourceMap);
  assert.equal(fmSaved.ok, true, fmSaved.error);
  assert.equal(fmSaved.markdown, "---\ntitle: X\ntags: [a]\n---\n\n# Heading\n\nUpdated body.\n");

  // C67.2: Typed HTML-like angle brackets are backslash-escaped for Obsidian/GitHub portability.
  const angleSave = serializeDocChecked(doc(p(t("use <div> and <!-- hidden --> and a < b"))));
  assert.equal(angleSave.ok, true, angleSave.error);
  assert.equal(angleSave.markdown, "use \\<div> and \\<!-- hidden --> and a < b");

  // C67.5: Table cells with NBSP or ideographic spaces at edges save cleanly.
  const unicodeTable = serializeDocChecked(doc({
    type: "table",
    content: [
      { type: "tableRow", content: [{ type: "tableHeader", content: [p(t("\u00a0Header\u3000"))] }] },
      { type: "tableRow", content: [{ type: "tableCell", content: [p(t("\u3000Value\u00a0"))] }] },
    ],
  }));
  assert.equal(unicodeTable.ok, true, unicodeTable.error);
  assert.equal(unicodeTable.markdown, "| Header |\n| --- |\n| Value |");
});

test("long bracket, footnote, and whitespace lines serialize and parse in linear time without stalling (C62, C65)", () => {
  const inputs = [
    "[ ".repeat(60000),
    "[a] ".repeat(40000),
    "[^".repeat(40000),
    `a${" ".repeat(200000)}b`,
    `a${" ".repeat(200000)}b\nc${" ".repeat(50000)}d`,
    `**a${" ".repeat(200000)}b**`,
  ];
  for (const text of inputs) {
    const start = performance.now();
    const check = checkVisualEditorFidelity(text);
    const saved = serializeDocChecked(check.doc, check.sourceMap);
    const elapsedMs = performance.now() - start;
    assert.equal(check.safeForVisual, true);
    assert.equal(saved.ok, true, saved.error);
    assert.ok(elapsedMs < 3000, `Expected linear runtime (<3s), took ${elapsedMs.toFixed(0)}ms`);
  }
});

test("lists without attrs, empty sub-items under text, Unicode spaces at emphasis edges, and C71 edge cases save cleanly (C68, C71)", () => {
  const t = (text, ...marks) => (marks.length ? { type: "text", text, marks } : { type: "text", text });
  const p = (...content) => ({ type: "paragraph", content });
  const doc = (...content) => ({ type: "doc", content });

  // C68.A: Lists without an `attrs` object still compute effectiveListTight on both sides.
  const noAttrsCases = [
    [
      "bulletList without attrs",
      doc({
        type: "bulletList",
        content: [
          { type: "listItem", content: [p(t("a")), p(t("b"))] },
          { type: "listItem", content: [p(t("c"))] },
        ],
      }),
      "- a\n\n  b\n\n- c",
    ],
    [
      "orderedList without attrs",
      doc({
        type: "orderedList",
        content: [
          { type: "listItem", content: [p(t("a")), p(t("b"))] },
          { type: "listItem", content: [p(t("c"))] },
        ],
      }),
      "1. a\n\n   b\n\n2. c",
    ],
    [
      "taskList without attrs",
      doc({
        type: "taskList",
        content: [
          { type: "taskItem", attrs: { checked: false }, content: [p(t("a")), p(t("b"))] },
          { type: "taskItem", attrs: { checked: true }, content: [p(t("c"))] },
        ],
      }),
      "- [ ] a\n\n  b\n\n- [x] c",
    ],
  ];
  for (const [name, d, expected] of noAttrsCases) {
    const r = serializeDocChecked(d);
    assert.equal(r.ok, true, `${name} failed: ${r.code} ${r.error}`);
    assert.equal(r.markdown, expected);
  }

  // C68.B: Empty sub-item directly under a text item emits a blank line instead of a Setext underline.
  const emptySubCases = [
    [
      "bullet empty sub-item",
      doc({
        type: "bulletList",
        content: [
          {
            type: "listItem",
            content: [p(t("a")), { type: "bulletList", content: [{ type: "listItem", content: [p()] }] }],
          },
        ],
      }),
      "- a\n\n  -",
    ],
    [
      "bullet empty sub-item followed by filled",
      doc({
        type: "bulletList",
        content: [
          {
            type: "listItem",
            content: [
              p(t("a")),
              {
                type: "bulletList",
                content: [
                  { type: "listItem", content: [p()] },
                  { type: "listItem", content: [p(t("b"))] },
                ],
              },
            ],
          },
        ],
      }),
      "- a\n\n  -\n  - b",
    ],
    [
      "ordered empty sub-item",
      doc({
        type: "orderedList",
        content: [
          {
            type: "listItem",
            content: [p(t("a")), { type: "orderedList", content: [{ type: "listItem", content: [p()] }] }],
          },
        ],
      }),
      "1. a\n\n   1.",
    ],
  ];
  for (const [name, d, expected] of emptySubCases) {
    const r = serializeDocChecked(d);
    assert.equal(r.ok, true, `${name} failed: ${r.code} ${r.error}`);
    assert.equal(r.markdown, expected);
  }

  // C68.C: NBSP and other Unicode whitespace at emphasis edges split outside delimiters.
  const nbspCases = [
    [
      "trailing NBSP in bold",
      doc(p(t("See\u00a0", { type: "bold" }))),
      "**See**\u00a0",
    ],
    [
      "leading NBSP in italic before plain text",
      doc(p(t("\u00a0note", { type: "italic" }), t(" here"))),
      "\u00a0*note* here",
    ],
    [
      "NBSP in the middle stays bold",
      doc(p(t("5\u00a0km", { type: "bold" }))),
      "**5\u00a0km**",
    ],
    [
      "ideographic space at strike edge",
      doc(p(t("old\u3000", { type: "strike" }), t("new"))),
      "~~old~~\u3000new",
    ],
  ];
  for (const [name, d, expected] of nbspCases) {
    const r = serializeDocChecked(d);
    assert.equal(r.ok, true, `${name} failed: ${r.code} ${r.error}`);
    assert.equal(r.markdown, expected);
  }

  // C71.1: Front matter with spaced keys, accented keys, quoted keys, and leading comments.
  for (const fm of [
    "---\ndate created: 2026-01-01\n---\n\nBody.\n",
    "---\ntítulo: Guía\n---\n\nBody.\n",
    "---\n\"custom key\": 42\n---\n\nBody.\n",
    "---\n# metadata\ntitle: Note\n---\n\nBody.\n",
  ]) {
    const check = checkVisualEditorFidelity(fm);
    assert.equal(check.safeForVisual, true, `Front matter should open cleanly: ${fm}`);
    assert.equal(check.doc.content[0].type, "rawMarkdownBlock");
    assert.equal(serializeDocToMarkdown(check.doc, check.sourceMap), fm);
  }

  // C71.2: Existing non-HTTP scheme links/autolinks open as opaque rawMarkdownBlock so edits don't break them.
  for (const line of [
    "Call [the desk](tel:+15550100) anytime.",
    "Open [vault](obsidian://open?vault=team) or <ftp://files.example.test/a.zip>.",
  ]) {
    const page = `${line}\n\nEditable paragraph.\n`;
    const check = checkVisualEditorFidelity(page);
    assert.equal(check.safeForVisual, true);
    assert.equal(check.doc.content[0].type, "rawMarkdownBlock");
    assert.equal(check.doc.content[1].type, "paragraph");
    const edited = structuredClone(check.doc);
    edited.content[1].content = [t("Updated paragraph.")];
    const saved = serializeDocChecked(edited, check.sourceMap);
    assert.equal(saved.ok, true, saved.error);
    assert.equal(saved.markdown, `${line}\n\nUpdated paragraph.\n`);
  }

  // C71.4: Typed backslash directly before a digit-leading email autolink saves cleanly.
  const bsEmail = serializeDocChecked(doc(p(t("\\<1a@example.test>"))));
  assert.equal(bsEmail.ok, true, bsEmail.error);
  assert.equal(bsEmail.markdown, "\\\\\\<1a@example.test>");

  // C71.5: Very long unsupported link address is truncated in the UNSUPPORTED_LINK_ADDRESS message.
  const longHref = `ftp://example.test/${"a".repeat(5000)}`;
  const longRes = serializeDocChecked(doc(p(t("click", { type: "link", attrs: { href: longHref } }))));
  assert.equal(longRes.ok, false);
  assert.equal(longRes.code, "UNSUPPORTED_LINK_ADDRESS");
  assert.ok(longRes.error.length < 300, `Expected shortened message, got length ${longRes.error.length}`);
  assert.ok(longRes.error.includes("…"));
});

test("images with disallowed protocols like ftp:// open as opaque rawMarkdownBlock and survive edits without backslash corruption (C77.3)", () => {
  const md = "See ![diagram](ftp://example.test/a.png) and [docs](https://example.test/docs).";
  const fidelity = checkVisualEditorFidelity(md);
  assert.equal(fidelity.doc.content.length, 1);
  assert.equal(fidelity.doc.content[0].type, "rawMarkdownBlock");
  assert.equal(fidelity.doc.content[0].attrs.raw, md);
  const checked = serializeDocChecked(fidelity.doc, fidelity.sourceMap);
  assert.equal(checked.ok, true, checked.error);
  assert.equal(checked.markdown, md);
});

test("pages with leading design: front matter and ua-<component> fences round-trip untouched in visual mode (A2, A3)", () => {
  const md = [
    "---",
    "owner: platform",
    "design:",
    "  style: blueprint",
    "  accent: cyan",
    "  cover: grid",
    "  type: technical",
    "  layout: reference",
    "---",
    "",
    "## Overview",
    "",
    "Introductory paragraph before edits.",
    "",
    "```ua-infobox",
    "title: At a glance",
    "rows:",
    "  - label: Owner",
    "    value: Platform",
    "    status: current",
    "```",
    "",
    "```ua-callout",
    "tone: tip",
    "title: Keep components",
    "body: Agents author structured YAML only.",
    "```",
    "",
  ].join("\n");

  const fidelity = checkVisualEditorFidelity(md);
  assert.equal(fidelity.safeForVisual, true, fidelity.reason);
  assert.equal(fidelity.doc.content[0].type, "rawMarkdownBlock");
  assert.ok(fidelity.doc.content[0].attrs.raw.includes("style: blueprint"));
  assert.equal(fidelity.roundTripped, md);

  // Editing an ordinary paragraph preserves front matter and both ua-* fences byte-for-byte.
  const edited = structuredClone(fidelity.doc);
  const para = edited.content.find(n => n.type === "paragraph");
  assert.ok(para, "Expected editable paragraph node");
  para.content = [{ type: "text", text: "Updated overview paragraph." }];

  const saved = serializeDocChecked(edited, fidelity.sourceMap);
  assert.equal(saved.ok, true, saved.error);
  assert.equal(
    saved.markdown,
    md.replace("Introductory paragraph before edits.", "Updated overview paragraph."),
  );
});
