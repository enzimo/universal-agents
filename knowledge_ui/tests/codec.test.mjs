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

test("fidelity guard trips to Raw Markdown for cross-block or 100%-raw pages and isolates single non-canonical blocks (C01, C56)", () => {
  const rawModeCases = [
    { name: "reference-link", body: "See [Release Docs][ref].\n\n[ref]: https://example.test/release" },
    { name: "underscore-emphasis-only", body: "Use _underscore italic_ and __underscore bold__." },
    { name: "setext-heading-only", body: "Legacy Title\n============" },
    { name: "two-space-hard-break-only", body: "First line  \nSecond line" },
    { name: "custom-table-spacing-only", body: "|A|B|\n|-|-|\n|1|2|" },
    { name: "inline-image-only", body: "![diagram](arch.png)" },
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

  // A page mixing normal blocks with an inline image opens in Visual mode with the image block isolated verbatim.
  const mixedPage = "Architecture:\n\n![diagram](arch.png)\n\nNext paragraph.";
  const mixedCheck = checkVisualEditorFidelity(mixedPage);
  assert.equal(mixedCheck.safeForVisual, true);
  assert.equal(mixedCheck.visualBlocks, 2);
  assert.equal(mixedCheck.preservedRawBlocks, 1);
  assert.equal(serializeDocToMarkdown(mixedCheck.doc, mixedCheck.sourceMap), mixedPage);

  // Editing only the first paragraph preserves the image block and third paragraph byte-for-byte.
  const edited = structuredClone(mixedCheck.doc);
  edited.content[0].content = [{ type: "text", text: "System Architecture:" }];
  assert.equal(
    serializeDocToMarkdown(edited, mixedCheck.sourceMap),
    "System Architecture:\n\n![diagram](arch.png)\n\nNext paragraph.",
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

test("everyday Markdown constructs and repository Markdown files open in visual mode with byte-for-byte preservation (C56)", () => {
  // 23 everyday constructs from C56 embedded in a two-block page: all 23 open in visual mode with 0 bytes rewritten.
  const everydayConstructs = [
    ["list under heading", "# Title\n- item one\n- item two"],
    ["two blank lines", "# Title\n\n\nSecond paragraph."],
    ["leading blank line", "\n# Title\n\nBody text."],
    ["padded table", "# Data\n\n| Name    | Value |\n| ------- | ----- |\n| alpha   | 1     |"],
    ["compact table divider", "# Data\n\n| A | B |\n|---|---|\n| 1 | 2 |"],
    ["bold over line break", "# Note\n\n**bold across\ntwo lines** here."],
    ["bold with code", "# Note\n\n**Run `pytest` now**."],
    ["bold link", "# Note\n\n**[Docs](https://example.test)**."],
    ["link with bold", "# Note\n\n[See **Docs**](https://example.test)."],
    ["ordered 1. repeated", "# Steps\n\n1. First\n1. Second"],
    ["4-space nested list", "# Nested\n\n- Parent\n    - Child"],
    ["heading then text", "# Heading\nParagraph immediately below."],
    ["angle-bracket href", "# Link\n\n[Spec](<https://example.test/a_(b>)."],
    ["HTML entity", "# Entities\n\nCopyright &copy; 2026."],
    ["tilde fence", "# Code\n\n~~~python\nprint(1)\n~~~"],
    ["fence with extra info", "# Code\n\n```python title=\"demo.py\"\nprint(1)\n```"],
    ["underscore emphasis", "# Style\n\nUse _italic_ and __bold__."],
    ["escaped underscore", "# Style\n\nKeep \\_literal\\_ text."],
    ["lowercase callout", "# Alert\n\n> [!note]\n> Lowercase header."],
    ["inline image", "# Diagram\n\n![arch](arch.png)"],
    ["asterisk hr", "# Split\n\n***\n\nAfter."],
    ["closing hashes heading", "# Title #\n\nBody."],
    ["asterisk bullet list", "# Bullets\n\n* First\n* Second"],
  ];

  let visualConstructs = 0;
  for (const [name, body] of everydayConstructs) {
    const check = checkVisualEditorFidelity(body);
    if (check.safeForVisual) {
      visualConstructs += 1;
      assert.equal(
        serializeDocToMarkdown(check.doc, check.sourceMap),
        body,
        `Byte-for-byte preservation failed for construct "${name}"`,
      );
    }
  }
  assert.equal(visualConstructs, everydayConstructs.length, "All 23 everyday constructs should open in visual mode");

  // Repository Markdown files regression floor: >= 95% open in visual mode with exact preservation.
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
  for (const filePath of mdFiles) {
    const content = fs.readFileSync(filePath, "utf8");
    const check = checkVisualEditorFidelity(content);
    if (check.safeForVisual) {
      repoVisual += 1;
      assert.equal(
        serializeDocToMarkdown(check.doc, check.sourceMap),
        content,
        `Exact preservation failed on ${path.relative(REPO_ROOT, filePath)}`,
      );
    }
  }
  const ratio = repoVisual / mdFiles.length;
  assert.ok(
    ratio >= 0.95,
    `Expected >= 95% of repo Markdown files to open in visual mode, got ${repoVisual}/${mdFiles.length}`,
  );
});
