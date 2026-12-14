import assert from "node:assert/strict";
import test from "node:test";
import { JSDOM } from "jsdom";
import { Editor } from "@tiptap/core";
import { DOMParser as PMDOMParser } from "@tiptap/pm/model";
import {
  checkVisualEditorFidelity,
  serializeDocChecked,
} from "../src/markdown/codec.mjs";
import { renderMathToHtml } from "../src/markdown/sanitizer.mjs";
import {
  createKnowledgeExtensions,
  parsePlainTextMarkdownForPaste,
  stripMergedTableSpansFromSlice,
} from "../src/editor/extensions.mjs";

function withJsdom(fn) {
  const dom = new JSDOM("<!doctype html><html><body><div id='root'></div></body></html>", {
    url: "http://127.0.0.1/knowledge",
  });
  const { window } = dom;
  const zeroRect = () => ({
    top: 0,
    left: 0,
    bottom: 0,
    right: 0,
    width: 0,
    height: 0,
    x: 0,
    y: 0,
    toJSON() {
      return {};
    },
  });
  if (!window.Range.prototype.getClientRects) {
    window.Range.prototype.getClientRects = () => ({ length: 0, item: () => null, [Symbol.iterator]: function* () {} });
  }
  if (!window.Range.prototype.getBoundingClientRect) {
    window.Range.prototype.getBoundingClientRect = zeroRect;
  }
  if (!window.Element.prototype.getClientRects) {
    window.Element.prototype.getClientRects = () => ({ length: 0, item: () => null, [Symbol.iterator]: function* () {} });
  }
  if (!window.HTMLElement.prototype.scrollIntoView) {
    window.HTMLElement.prototype.scrollIntoView = () => {};
  }
  if (!window.requestAnimationFrame) {
    window.requestAnimationFrame = cb => setTimeout(() => cb(Date.now()), 0);
    window.cancelAnimationFrame = id => clearTimeout(id);
  }

  const keys = [
    "window",
    "document",
    "Node",
    "Text",
    "Element",
    "HTMLElement",
    "SVGElement",
    "DocumentFragment",
    "DOMParser",
    "Range",
    "Selection",
    "MutationObserver",
    "Event",
    "CustomEvent",
    "KeyboardEvent",
    "getComputedStyle",
    "requestAnimationFrame",
    "cancelAnimationFrame",
  ];
  const saved = new Map();
  for (const key of keys) {
    saved.set(key, Object.getOwnPropertyDescriptor(globalThis, key));
    Object.defineProperty(globalThis, key, {
      configurable: true,
      writable: true,
      value: window[key],
    });
  }

  try {
    return fn(dom);
  } finally {
    for (const [key, desc] of saved.entries()) {
      if (desc) Object.defineProperty(globalThis, key, desc);
      else delete globalThis[key];
    }
    dom.window.close();
  }
}

function createRealEditor(markdown = "", { extensions = null } = {}) {
  const host = document.createElement("div");
  document.body.appendChild(host);
  const fidelity = checkVisualEditorFidelity(markdown);
  assert.equal(fidelity.safeForVisual, true, `Expected visual-editable fixture: ${fidelity.reason}`);
  const editor = new Editor({
    element: host,
    extensions: extensions || createKnowledgeExtensions(),
    content: fidelity.doc,
  });
  return { editor, sourceMap: fidelity.sourceMap, host };
}

function saveChecked(editor, sourceMap = null) {
  const res = serializeDocChecked(editor.getJSON(), sourceMap);
  assert.equal(res.ok, true, `Expected serializeDocChecked ok, got error: ${res.error}`);
  return res.markdown;
}

/**
 * Simulates typing characters through ProseMirror's real `handleTextInput`
 * pipeline so TipTap input rules run identically to browser typing.
 */
function typeText(editor, text) {
  for (const ch of text) {
    const { view } = editor;
    const { from, to } = view.state.selection;
    let handled = false;
    view.someProp("handleTextInput", fn => {
      if (fn(view, from, to, ch)) {
        handled = true;
        return true;
      }
      return false;
    });
    if (!handled) {
      view.dispatch(view.state.tr.insertText(ch, from, to));
    }
  }
}

function findTextOffset(editor, needle) {
  let foundPos = null;
  editor.state.doc.descendants((node, pos) => {
    if (foundPos !== null) return false;
    if (node.isText && typeof node.text === "string") {
      const idx = node.text.indexOf(needle);
      if (idx !== -1) {
        foundPos = pos + idx;
        return false;
      }
    }
    return true;
  });
  return foundPos;
}

function assertNoNewlinesInTextNodes(doc) {
  doc.descendants(node => {
    if (node.type.name === "codeBlock" || node.type.name === "rawMarkdownBlock") {
      return false;
    }
    if (node.isText) {
      assert.equal(
        /[\r\n]/.test(node.text || ""),
        false,
        `Unexpected newline in text node: ${JSON.stringify(node.text)}`,
      );
    }
    return true;
  });
}

test("createKnowledgeExtensions() with no arguments instantiates a real TipTap Editor (C85)", () => {
  withJsdom(() => {
    const { editor, sourceMap } = createRealEditor("Hello **world**.");
    try {
      assert.equal(saveChecked(editor, sourceMap), "Hello **world**.");
    } finally {
      editor.destroy();
    }
  });
});

test("wrapped paragraphs, lists, quotes, and callouts keep soft line ends across edits, joins, and H2 toggle (C78)", () => {
  withJsdom(() => {
    const md = [
      "First paragraph.",
      "",
      "The popups opening and",
      "closing (panel) and the",
      "intro's word.",
      "",
      "- List item line one",
      "  list item line two",
      "",
      "> Quote line one",
      "> quote line two",
      "",
      "> [!NOTE] Heads up",
      "> Callout line one",
      "> callout line two",
    ].join("\n");

    // 1. Typing one character into each wrapped block preserves every soft line end (zero `\` hard breaks).
    {
      const { editor, sourceMap } = createRealEditor(md);
      try {
        assertNoNewlinesInTextNodes(editor.state.doc);

        const popupsPos = findTextOffset(editor, "popups") + "popups".length;
        editor.commands.setTextSelection(popupsPos);
        typeText(editor, "X");

        const listPos = findTextOffset(editor, "List item") + "List item".length;
        editor.commands.setTextSelection(listPos);
        typeText(editor, "Y");

        const quotePos = findTextOffset(editor, "Quote line") + "Quote line".length;
        editor.commands.setTextSelection(quotePos);
        typeText(editor, "Z");

        const calloutPos = findTextOffset(editor, "Callout line") + "Callout line".length;
        editor.commands.setTextSelection(calloutPos);
        typeText(editor, "W");

        const saved = saveChecked(editor, sourceMap);
        const expected = md
          .replace("popups", "popupsX")
          .replace("List item", "List itemY")
          .replace("Quote line", "Quote lineZ")
          .replace("Callout line", "Callout lineW");
        assert.equal(saved, expected);
        assert.equal(saved.includes("\\\n"), false);
      } finally {
        editor.destroy();
      }
    }

    // 2. Joining two paragraphs preserves wrapped line ends without turning them into hard breaks.
    {
      const joinMd = "First para.\n\nThe popups opening and\nclosing (panel) and the\nintro's word.";
      const { editor, sourceMap } = createRealEditor(joinMd);
      try {
        const startOfSecond = findTextOffset(editor, "The popups");
        editor.commands.setTextSelection(startOfSecond);
        editor.commands.joinBackward();
        const saved = saveChecked(editor, sourceMap);
        assert.equal(
          saved,
          "First para.The popups opening and\nclosing (panel) and the\nintro's word.",
        );
        assert.equal(saved.includes("\\\n"), false);
      } finally {
        editor.destroy();
      }
    }

    // 3. Toggling H2 on and off on a wrapped paragraph preserves wrapped line ends.
    {
      const h2Md = "The popups opening and\nclosing (panel) and the\nintro's word.";
      const { editor, sourceMap } = createRealEditor(h2Md);
      try {
        const pos = findTextOffset(editor, "popups");
        editor.commands.setTextSelection(pos);
        editor.commands.toggleHeading({ level: 2 });
        editor.commands.toggleHeading({ level: 2 });
        const saved = saveChecked(editor, sourceMap);
        assert.equal(saved, h2Md);
        assert.equal(saved.includes("\\\n"), false);
      } finally {
        editor.destroy();
      }
    }

    // 4. Deleting all text on the middle line of a 3-line wrapped paragraph collapses the
    //    duplicate softBreak cleanly instead of splitting into two paragraphs.
    {
      const threeLine = "Line one\nmiddle\nline three";
      const { editor, sourceMap } = createRealEditor(threeLine);
      try {
        const midStart = findTextOffset(editor, "middle");
        editor.commands.deleteRange({ from: midStart, to: midStart + "middle".length });
        const saved = saveChecked(editor, sourceMap);
        assert.equal(saved, "Line one\nline three");
      } finally {
        editor.destroy();
      }
    }
  });
});

test("every toolbar and slash command produces valid canonical Markdown (C85)", () => {
  withJsdom(() => {
    const { editor } = createRealEditor("Start");
    try {
      // H1 -> H2 -> H3 -> back to paragraph with marks
      editor.chain().setTextSelection(1).toggleHeading({ level: 1 }).run();
      assert.equal(saveChecked(editor), "# Start");
      editor.chain().setTextSelection(1).toggleHeading({ level: 2 }).run();
      assert.equal(saveChecked(editor), "## Start");
      editor.chain().setTextSelection(1).toggleHeading({ level: 3 }).run();
      assert.equal(saveChecked(editor), "### Start");
      editor.chain().setTextSelection(1).setParagraph().run();

      editor.chain().selectAll().toggleBold().run();
      assert.equal(saveChecked(editor), "**Start**");
      editor.chain().selectAll().toggleItalic().run();
      assert.equal(saveChecked(editor), "***Start***");
      editor.chain().selectAll().toggleStrike().run();
      assert.equal(saveChecked(editor), "~~***Start***~~");
      editor.chain().selectAll().unsetStrike().unsetItalic().unsetBold().toggleCode().run();
      assert.equal(saveChecked(editor), "`Start`");
      editor
        .chain()
        .selectAll()
        .unsetCode()
        .setLink({ href: "https://example.test/docs" })
        .run();
      assert.equal(saveChecked(editor), "[Start](https://example.test/docs)");

      // Lists & blockquote
      editor.commands.setContent({ type: "doc", content: [{ type: "paragraph", content: [{ type: "text", text: "One" }] }] });
      editor.chain().setTextSelection(1).toggleBulletList().run();
      assert.equal(saveChecked(editor), "- One");
      editor.chain().setTextSelection(findTextOffset(editor, "One")).toggleOrderedList().run();
      assert.equal(saveChecked(editor), "1. One");
      editor.chain().setTextSelection(findTextOffset(editor, "One")).toggleTaskList().run();
      assert.equal(saveChecked(editor), "- [ ] One");
      editor.chain().setTextSelection(findTextOffset(editor, "One")).toggleTaskList().toggleBlockquote().run();
      assert.equal(saveChecked(editor), "> One");

      // Callout, table (+row/-row/+col/-col/delete), code block, math block, inline math, mermaid, wikilink, hr
      editor.commands.setContent({
        type: "doc",
        content: [
          {
            type: "callout",
            attrs: { calloutType: "warning", title: "Careful" },
            content: [{ type: "paragraph", content: [{ type: "text", text: "Watch out" }] }],
          },
          { type: "codeBlock", attrs: { language: "python" }, content: [{ type: "text", text: "print(1)" }] },
          { type: "mathBlock", attrs: { tex: "E = mc^2", singleLine: false } },
          { type: "mermaidBlock", attrs: { source: "graph TD\n  A --> B" } },
          {
            type: "paragraph",
            content: [
              { type: "text", text: "See " },
              { type: "wikilink", attrs: { target: "roadmap", label: null, pipeEscaped: false } },
              { type: "text", text: " and " },
              { type: "mathInline", attrs: { tex: "x^2" } },
            ],
          },
          { type: "horizontalRule" },
        ],
      });
      const richMd = saveChecked(editor);
      assert.ok(richMd.includes("> [!WARNING] Careful\n> Watch out"));
      assert.ok(richMd.includes("```python\nprint(1)\n```"));
      assert.ok(richMd.includes("$$\nE = mc^2\n$$"));
      assert.ok(richMd.includes("```mermaid\ngraph TD\n  A --> B\n```"));
      assert.ok(richMd.includes("See [[roadmap]] and $x^2$"));
      assert.ok(richMd.includes("---"));

      // Interactive table commands
      editor.commands.setContent({ type: "doc", content: [{ type: "paragraph" }] });
      editor.commands.insertTable({ rows: 2, cols: 2, withHeaderRow: true });
      editor.commands.addRowAfter();
      editor.commands.addColumnAfter();
      let tableMd = saveChecked(editor);
      assert.equal(tableMd.split("\n").length, 4); // header + sep + 2 body rows
      assert.equal(tableMd.split("\n")[0].split("|").length - 2, 3); // 3 columns
      // Move into a body row and delete it + delete a column + delete table
      editor.commands.goToNextCell();
      editor.commands.goToNextCell();
      editor.commands.goToNextCell();
      assert.equal(editor.isActive("tableHeader"), false);
      editor.commands.deleteRow();
      editor.commands.deleteColumn();
      tableMd = saveChecked(editor);
      assert.equal(tableMd.split("\n").length, 3); // header + sep + 1 body row
      assert.equal(tableMd.split("\n")[0].split("|").length - 2, 2); // 2 columns
      editor.commands.deleteTable();
      assert.equal(saveChecked(editor), "");
    } finally {
      editor.destroy();
    }
  });
});

test("Markdown typing shortcuts, [[wikilink]] & $math$ input rules, and safe star handling (C83, C85)", () => {
  withJsdom(() => {
    const cases = [
      { input: "# Heading", expected: "# Heading" },
      { input: "- Bullet", expected: "- Bullet" },
      { input: "1. First", expected: "1. First" },
      { input: "> Quoted", expected: "> Quoted" },
      { input: "[ ] Todo", expected: "- [ ] Todo" },
      { input: "```js const a = 1;", expected: "```js\nconst a = 1;\n```" },
      { input: "Make **bold** now", expected: "Make **bold** now" },
      { input: "Make _italic_ now", expected: "Make *italic* now" },
      { input: "See [[home]] here", expected: "See [[home]] here" },
      { input: "See [[roadmap|Roadmap]] here", expected: "See [[roadmap|Roadmap]] here" },
      { input: "Formula $x^2$ here", expected: "Formula $x^2$ here" },
      // C83.4: star italic input rule disabled so math expressions never italicize `3`.
      { input: "2 * 3 * 4", expected: "2 * 3 * 4" },
      // Currency with space inside `$` stays plain text (not inline math).
      { input: "Costs $ 5 $ total", expected: "Costs $ 5 $ total" },
    ];

    for (const { input, expected } of cases) {
      const { editor } = createRealEditor("");
      try {
        editor.commands.setTextSelection(1);
        const lines = input.split("\n");
        for (let i = 0; i < lines.length; i += 1) {
          if (i > 0) {
            if (editor.isActive("codeBlock")) {
              editor.commands.newlineInCode();
            } else {
              editor.commands.enter();
            }
          }
          typeText(editor, lines[i]);
        }
        const saved = saveChecked(editor);
        assert.equal(saved, expected, `Input "${input}" saved as ${JSON.stringify(saved)}`);
      } finally {
        editor.destroy();
      }
    }

    // Inside a code block, typing [[home]] and $x^2$ must remain literal code text.
    {
      const { editor } = createRealEditor("```txt\n\n```");
      try {
        editor.commands.setTextSelection(1);
        typeText(editor, "[[home]] $x^2$");
        assert.equal(saveChecked(editor), "```txt\n[[home]] $x^2$\n```");
      } finally {
        editor.destroy();
      }
    }
  });
});

test("Enter does not copy sourceBlockId (C86.4) and list indentation / paragraph split save cleanly (C85)", () => {
  withJsdom(() => {
    const md = "First sentence.\n\n- Parent\n- Child";
    const { editor, sourceMap } = createRealEditor(md);
    try {
      // Split first paragraph via Enter and verify new paragraph gets sourceBlockId: null.
      const splitPos = findTextOffset(editor, "sentence.");
      editor.commands.setTextSelection(splitPos);
      editor.commands.splitBlock();
      const json = editor.getJSON();
      assert.equal(json.content[0].attrs?.sourceBlockId, "b0");
      assert.equal(json.content[1].attrs?.sourceBlockId, null);

      // Indent second list item into nested list.
      const childPos = findTextOffset(editor, "Child");
      editor.commands.setTextSelection(childPos);
      assert.equal(editor.commands.sinkListItem("listItem"), true);

      const saved = saveChecked(editor, sourceMap);
      assert.equal(saved, "First\n\nsentence.\n\n- Parent\n  - Child");
    } finally {
      editor.destroy();
    }
  });
});

test("plain-text Markdown paste and HTML merged-cell table paste work cleanly (C83.3, C86.3)", () => {
  withJsdom(() => {
    const { editor } = createRealEditor("Last one.");
    try {
      // Paste multi-block Markdown after "Last one."
      const endPos = findTextOffset(editor, "Last one.") + "Last one.".length;
      editor.commands.setTextSelection(endPos);
      const pastedMd = "# Pasted heading\n\n- item **bold**\n- [[roadmap]]\n\n| A | B |\n| --- | --- |\n| 1 | 2 |";
      const slice = parsePlainTextMarkdownForPaste(pastedMd, editor.schema, {
        isInCodeBlock: false,
        canInsertBlocks: true,
      });
      assert.ok(slice, "Expected Markdown paste slice");
      editor.view.dispatch(editor.state.tr.replaceSelection(slice));
      const saved = saveChecked(editor);
      assert.equal(saved, `Last one.\n\n${pastedMd}`);

      // Plain text with raw HTML that opens as rawMarkdownBlock stays null (default plain paste).
      const htmlBlockSlice = parsePlainTextMarkdownForPaste("<div>raw</div>", editor.schema);
      assert.equal(htmlBlockSlice, null);

      // Inside a code block, Markdown paste returns null so code stays literal.
      assert.equal(
        parsePlainTextMarkdownForPaste("# Heading", editor.schema, { isInCodeBlock: true }),
        null,
      );

      // Pasted HTML table with merged cells (colspan=2, rowspan=2) is normalized to colspan=1/rowspan=1.
      const wrapper = document.createElement("div");
      wrapper.innerHTML =
        "<table><tr><th colspan='2'>H1</th></tr><tr><td rowspan='2'>A</td><td>B</td></tr></table>";
      const rawSlice = PMDOMParser.fromSchema(editor.schema).parseSlice(wrapper);
      const cleanSlice = stripMergedTableSpansFromSlice(rawSlice);
      editor.commands.setContent({ type: "doc", content: [{ type: "paragraph" }] });
      editor.view.dispatch(editor.state.tr.replaceSelection(cleanSlice));
      // Verify no cell has colspan > 1 or rowspan > 1.
      editor.state.doc.descendants(node => {
        if (node.type.name === "tableCell" || node.type.name === "tableHeader") {
          assert.equal(Number(node.attrs.colspan ?? 1), 1);
          assert.equal(Number(node.attrs.rowspan ?? 1), 1);
        }
      });
    } finally {
      editor.destroy();
    }
  });
});

test("editor formula rendering keeps KaTeX layout classes (C80) and refused edits recover via Undo (C81)", () => {
  // C80: KaTeX output keeps `.katex` and fraction markup instead of being stripped by DOMPurify.
  const fracHtml = renderMathToHtml("\\frac{1}{2}", { displayMode: true });
  assert.ok(fracHtml.includes('class="katex"'), "Expected .katex class in rendered formula");
  assert.ok(fracHtml.includes("mfrac") || fracHtml.includes("frac-line"), "Expected fraction layout markup");

  // C81: Refused edit names Undo (not 'Switch to Raw Markdown') and undo restores valid Markdown.
  withJsdom(() => {
    const { editor, sourceMap } = createRealEditor("Last one.");
    try {
      const dotPos = findTextOffset(editor, ".");
      editor.chain().setTextSelection({ from: dotPos, to: dotPos + 1 }).toggleBold().run();
      const failed = serializeDocChecked(editor.getJSON(), sourceMap);
      assert.equal(failed.ok, false);
      assert.ok(failed.error.includes("Undo"), `Expected Undo guidance, got: ${failed.error}`);
      assert.equal(
        failed.error.includes("Switch to Raw Markdown"),
        false,
        `Refusal must not promise blocked Raw Markdown switch: ${failed.error}`,
      );

      assert.equal(editor.commands.undo(), true);
      assert.equal(saveChecked(editor, sourceMap), "Last one.");
    } finally {
      editor.destroy();
    }
  });
});
