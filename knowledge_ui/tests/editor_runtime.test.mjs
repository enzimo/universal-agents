import assert from "node:assert/strict";
import test from "node:test";
import { JSDOM } from "jsdom";
import { Editor } from "@tiptap/core";
import { DOMParser as PMDOMParser } from "@tiptap/pm/model";
import { CellSelection } from "@tiptap/pm/tables";
import {
  checkVisualEditorFidelity,
  serializeDocChecked,
} from "../src/markdown/codec.mjs";
import { renderMathToHtml } from "../src/markdown/sanitizer.mjs";
import {
  KNOWLEDGE_EDITOR_PASTE_RULES,
  PASTE_PLAIN_TEXT_FALLBACK_NOTICE,
  SLASH_COMMANDS,
  createKnowledgeExtensions,
  filterSlashCommands,
  isBlockInsertCommand,
  normalizePastedSlice,
  parsePlainTextMarkdownForPaste,
  runEditorInsertCommand,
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
  if (!window.ClipboardEvent) {
    window.ClipboardEvent = class ClipboardEvent extends window.Event {
      constructor(type, init = {}) {
        super(type, init);
        this.clipboardData = init.clipboardData || null;
      }
    };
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
    "ClipboardEvent",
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

function createRealEditor(markdown = "", { extensions = null, onPasteNotice = null } = {}) {
  const host = document.createElement("div");
  document.body.appendChild(host);
  const fidelity = checkVisualEditorFidelity(markdown);
  assert.equal(fidelity.safeForVisual, true, `Expected visual-editable fixture: ${fidelity.reason}`);
  const editor = new Editor({
    element: host,
    extensions:
      extensions ||
      createKnowledgeExtensions({
        onPasteNotice,
        getSourceMap: () => fidelity.sourceMap,
      }),
    enablePasteRules: KNOWLEDGE_EDITOR_PASTE_RULES,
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

function pressEnter(editor) {
  const { view } = editor;
  const evt = new KeyboardEvent("keydown", { key: "Enter", keyCode: 13, which: 13 });
  let handled = false;
  view.someProp("handleKeyDown", fn => {
    if (fn(view, evt)) {
      handled = true;
      return true;
    }
    return false;
  });
  if (!handled) {
    editor.commands.enter();
  }
}

function findTableCells(editor) {
  const cells = [];
  editor.state.doc.descendants((node, pos) => {
    if (node.type.name === "tableCell" || node.type.name === "tableHeader") {
      cells.push({ type: node.type.name, pos, text: node.textContent });
    }
  });
  return cells;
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

test("wrapped paragraphs and list items keep newlines when converted to or joined into a code block, and code-to-list removes raw newlines (C87, C91.2)", () => {
  withJsdom(() => {
    // 1. Toolbar / slash `codeBlock` on a 3-line wrapped paragraph keeps all 3 lines.
    {
      const { editor, sourceMap } = createRealEditor("Line one\nmiddle\nline three");
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "middle"));
        assert.equal(runEditorInsertCommand(editor, "codeBlock"), true);
        assert.equal(saveChecked(editor, sourceMap), "```\nLine one\nmiddle\nline three\n```");
      } finally {
        editor.destroy();
      }
    }

    // 2. Typing three backticks + space at start of a 3-line wrapped paragraph keeps all 3 lines.
    {
      const { editor, sourceMap } = createRealEditor("Line one\nmiddle\nline three");
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "Line one"));
        typeText(editor, "``` ");
        assert.equal(saveChecked(editor, sourceMap), "```\nLine one\nmiddle\nline three\n```");
      } finally {
        editor.destroy();
      }
    }

    // 3. Wrapped list item turned into a code block keeps its newline.
    {
      const { editor, sourceMap } = createRealEditor("- item one\n  item two");
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "item one"));
        assert.equal(runEditorInsertCommand(editor, "codeBlock"), true);
        const saved = saveChecked(editor, sourceMap);
        assert.ok(saved.includes("item one\nitem two"), `Expected preserved newline, got:\n${saved}`);
      } finally {
        editor.destroy();
      }
    }

    // 4. Joining a wrapped paragraph into a preceding code block keeps its remaining newlines.
    {
      const { editor, sourceMap } = createRealEditor("```\nalpha one\n```\n\nLine one\nmiddle\nline three");
      try {
        const startOfPara = findTextOffset(editor, "Line one");
        editor.commands.setTextSelection(startOfPara);
        editor.commands.joinBackward();
        const saved = saveChecked(editor, sourceMap);
        assert.equal(saved, "```\nalpha oneLine one\nmiddle\nline three\n```");
      } finally {
        editor.destroy();
      }
    }

    // 5. Reverse (C91.2): Turning a multi-line code block into a bullet list leaves zero raw `\n` in text nodes.
    {
      const { editor, sourceMap } = createRealEditor("```\nalpha one\nbeta two\n```");
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "alpha one"));
        assert.equal(runEditorInsertCommand(editor, "bulletList"), true);
        assertNoNewlinesInTextNodes(editor.state.doc);
        const saved = saveChecked(editor, sourceMap);
        assert.equal(saved, "- alpha one\\\n  beta two");
      } finally {
        editor.destroy();
      }
    }
    // 6. C94.1: Turning a paragraph with wikilink, mathInline, and footnoteRef into a code block keeps their source text.
    {
      const md = "See [[roadmap]] and [[plan|Plan]] and $x^2$ and a note[^1] here.\n\n[^1]: Footnote text.";
      const { editor, sourceMap } = createRealEditor(md);
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "See "));
        assert.equal(runEditorInsertCommand(editor, "codeBlock"), true);
        const saved = saveChecked(editor, sourceMap);
        assert.equal(
          saved,
          "```\nSee [[roadmap]] and [[plan|Plan]] and $x^2$ and a note[^1] here.\n```\n\n[^1]: Footnote text.",
        );
        // Undo restores the inline atoms in the paragraph.
        assert.equal(editor.commands.undo(), true);
        assert.equal(saveChecked(editor, sourceMap), md);
      } finally {
        editor.destroy();
      }
    }
  });
});

test("every SLASH_COMMANDS entry produces expected Markdown in a paragraph and respects list, table, and footnote boundaries (C85, C90.1, C91.4, C94.2, C94.5)", () => {
  withJsdom(() => {
    // Paragraph context (C94.5): assert exact saved Markdown for every slash command.
    const expectedInParagraph = {
      h1: "# Start",
      h2: "## Start",
      h3: "### Start",
      bulletList: "- Start",
      orderedList: "1. Start",
      taskList: "- [ ] Start",
      calloutNote: "Start\n\n> [!NOTE]",
      calloutWarning: "Start\n\n> [!WARNING]",
      blockquote: "> Start",
      table: "Start\n\n|  |  |  |\n| --- | --- | --- |\n|  |  |  |\n|  |  |  |",
      codeBlock: "```\nStart\n```",
      mathBlock: "Start\n\n$$\nE = mc^2\n$$",
      mathInline: "Start$x^2$",
      mermaidBlock: "Start\n\n```mermaid\ngraph TD\n  A[Start] --> B[End]\n```",
      wikilink: "Start[[home]]",
      horizontalRule: "Start\n\n---",
    };
    assert.equal(
      Object.keys(expectedInParagraph).length,
      SLASH_COMMANDS.length,
      "Expected exact Markdown table to cover every SLASH_COMMANDS entry",
    );
    for (const cmd of SLASH_COMMANDS) {
      const { editor } = createRealEditor("Start");
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "Start") + "Start".length);
        assert.equal(runEditorInsertCommand(editor, cmd.id), true, `Expected ${cmd.id} to run in paragraph`);
        assertNoNewlinesInTextNodes(editor.state.doc);
        const saved = saveChecked(editor);
        assert.equal(
          saved,
          expectedInParagraph[cmd.id],
          `Paragraph command ${cmd.id} produced unexpected Markdown`,
        );
      } finally {
        editor.destroy();
      }
    }

    // List item context: every slash command saves cleanly without leaving the doc refused.
    for (const cmd of SLASH_COMMANDS) {
      const { editor } = createRealEditor("- Item text");
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "Item text") + "Item text".length);
        runEditorInsertCommand(editor, cmd.id);
        assertNoNewlinesInTextNodes(editor.state.doc);
        saveChecked(editor);
      } finally {
        editor.destroy();
      }
    }

    // Table cell & footnote definition contexts (C91.4, C94.2): block commands are hidden & refused;
    // inline commands succeed; typing `---` stays literal instead of splitting the container.
    assert.deepEqual(
      filterSlashCommands("", { inTable: true }).map(c => c.id),
      ["mathInline", "wikilink"],
    );
    assert.deepEqual(
      filterSlashCommands("", { inSingleParagraph: true }).map(c => c.id),
      ["mathInline", "wikilink"],
    );
    for (const cmd of SLASH_COMMANDS) {
      const { editor } = createRealEditor("| A | B |\n| --- | --- |\n| 1 | 2 |");
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "1") + 1);
        const ran = runEditorInsertCommand(editor, cmd.id);
        if (isBlockInsertCommand(cmd.id)) {
          assert.equal(ran, false, `Block command ${cmd.id} must be refused inside a table cell`);
        } else {
          assert.equal(ran, true, `Inline command ${cmd.id} must work inside a table cell`);
        }
        assertNoNewlinesInTextNodes(editor.state.doc);
        saveChecked(editor);
      } finally {
        editor.destroy();
      }
    }
    for (const cmd of SLASH_COMMANDS) {
      const { editor } = createRealEditor("Ref[^1]\n\n[^1]: Note text");
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "Note text") + "Note text".length);
        const ran = runEditorInsertCommand(editor, cmd.id);
        if (isBlockInsertCommand(cmd.id)) {
          assert.equal(
            ran,
            false,
            `Block command ${cmd.id} must be refused inside a footnote definition`,
          );
        } else {
          assert.equal(ran, true, `Inline command ${cmd.id} must work inside a footnote definition`);
        }
        assertNoNewlinesInTextNodes(editor.state.doc);
        saveChecked(editor);
      } finally {
        editor.destroy();
      }
    }

    // C94.2: Typing `---` in an empty table cell or footnote definition keeps literal `---`
    // and never splits the table or footnote; pasting 3 lines into a footnote flattens cleanly.
    {
      const { editor } = createRealEditor("| A | B |\n| --- | --- |\n|  | 2 |");
      try {
        const cells = findTableCells(editor);
        editor.commands.setTextSelection(cells[2].pos + 2);
        typeText(editor, "---");
        assert.equal(saveChecked(editor), "| A | B |\n| --- | --- |\n| --- | 2 |");
      } finally {
        editor.destroy();
      }
    }
    {
      const notices = [];
      const { editor } = createRealEditor("Ref[^1]\n\n[^1]: Note", {
        onPasteNotice: msg => notices.push(msg),
      });
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "Note") + "Note".length);
        typeText(editor, " ");
        editor.view.pasteText("Alice\nBob\nCarol");
        assert.equal(saveChecked(editor), "Ref[^1]\n\n[^1]: Note Alice Bob Carol");
        assert.deepEqual(notices, []);
      } finally {
        editor.destroy();
      }
    }
    {
      const { editor } = createRealEditor("Ref[^1]\n\n[^1]: ");
      try {
        let fnParaPos = null;
        editor.state.doc.descendants((node, pos) => {
          if (node.type.name === "footnoteDefinition" && fnParaPos === null) {
            fnParaPos = pos + 2;
          }
        });
        editor.commands.setTextSelection(fnParaPos);
        typeText(editor, "---");
        assert.equal(saveChecked(editor), "Ref[^1]\n\n[^1]: ---");
      } finally {
        editor.destroy();
      }
    }

    // Interactive marks + table row/column/delete controls
    {
      const { editor } = createRealEditor("Start");
      try {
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

        // Interactive table commands
        editor.commands.setContent({ type: "doc", content: [{ type: "paragraph" }] });
        runEditorInsertCommand(editor, "table");
        editor.commands.addRowAfter();
        editor.commands.addColumnAfter();
        let tableMd = saveChecked(editor);
        assert.equal(tableMd.split("\n").length, 5); // header + sep + 3 body rows
        assert.equal(tableMd.split("\n")[0].split("|").length - 2, 4); // 4 columns
        // Move into a body row and delete it + delete a column + delete table
        for (let i = 0; i < 4; i += 1) editor.commands.goToNextCell();
        assert.equal(editor.isActive("tableHeader"), false);
        editor.commands.deleteRow();
        editor.commands.deleteColumn();
        tableMd = saveChecked(editor);
        assert.equal(tableMd.split("\n").length, 4); // header + sep + 2 body rows
        assert.equal(tableMd.split("\n")[0].split("|").length - 2, 3); // 3 columns
        editor.commands.deleteTable();
        assert.equal(saveChecked(editor), "");
      } finally {
        editor.destroy();
      }
    }
  });
});

test("Markdown typing shortcuts, [[wikilink]] & $math$ input rules, price ranges, bold/italic after softBreak, and safe star handling (C83, C85, C88, C91.1)", () => {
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
      { input: "Formula $x^2$.", expected: "Formula $x^2$." },
      { input: "Formula $2x + 1$ here", expected: "Formula $2x + 1$ here" },
      // C94.3: Mathematical prose with hyphen, apostrophe, quotes, and slash converts cleanly.
      {
        input: "an $n$-dimensional space, the $k$-th, $x$'s",
        expected: "an $n$-dimensional space, the $k$-th, $x$'s",
      },
      { input: "ratio $a$/$b$ holds", expected: "ratio $a$/$b$ holds" },
      { input: 'quoted "$x$" here', expected: 'quoted "$x$" here' },
      // C88: Price ranges and double-star expressions stay plain text and save cleanly.
      { input: "costs $5-$10 a month", expected: "costs $5-$10 a month" },
      { input: "costs $5/$10 or $5,$10", expected: "costs $5/$10 or $5,$10" },
      { input: "US$5 and US$6", expected: "US$5 and US$6" },
      { input: "2 ** 3 ** 4", expected: "2 ** 3 ** 4" },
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

    // C91.1: Typing `**bold**` and `_it_` directly after a softBreak (wrapped line end)
    // and directly after a wikilink formats them instead of escaping the delimiters.
    {
      const { editor, sourceMap } = createRealEditor("Line one\nmiddle\nline three");
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "middle"));
        typeText(editor, "**bold** ");
        editor.commands.setTextSelection(findTextOffset(editor, "line three"));
        typeText(editor, "_it_ ");
        const saved = saveChecked(editor, sourceMap);
        assert.equal(saved, "Line one\n**bold** middle\n*it* line three");
      } finally {
        editor.destroy();
      }
    }
    {
      const { editor } = createRealEditor("");
      try {
        editor.commands.setTextSelection(1);
        typeText(editor, "[[home]]**bold**");
        assert.equal(saveChecked(editor), "[[home]]**bold**");
      } finally {
        editor.destroy();
      }
    }

    // C94.3: Inline math right before Enter converts to mathInline and starts a new paragraph/list item.
    {
      const { editor } = createRealEditor("");
      try {
        editor.commands.setTextSelection(1);
        typeText(editor, "see $x^2$");
        pressEnter(editor);
        typeText(editor, "next line");
        assert.equal(saveChecked(editor), "see $x^2$\n\nnext line");
      } finally {
        editor.destroy();
      }
    }
    {
      const { editor } = createRealEditor("");
      try {
        editor.commands.setTextSelection(1);
        typeText(editor, "- see $x^2$");
        pressEnter(editor);
        typeText(editor, "second");
        assert.equal(saveChecked(editor), "- see $x^2$\n- second");
      } finally {
        editor.destroy();
      }
    }

    // C95: Pressing Enter right after a dollar sign never crosses a wikilink,
    // soft line end, hard break, or footnote mark, never writes U+FFFC, and
    // leaves `$x$` before a digit in a table cell or footnote definition saveable.
    {
      const { editor } = createRealEditor("Seats cost \\$5 each on [[roadmap]], or 50\\$ per team.");
      try {
        const afterDollar = findTextOffset(editor, "50$") + "50$".length;
        editor.commands.setTextSelection(afterDollar);
        pressEnter(editor);
        const saved = saveChecked(editor);
        assert.equal(saved.includes("\ufffc"), false);
        assert.equal(saved, "Seats cost \\$5 each on [[roadmap]], or 50\\$\n\nper team.");
      } finally {
        editor.destroy();
      }
    }
    {
      const { editor } = createRealEditor("Seats cost \\$5 on the basic plan,\nor 50\\$ per team.");
      try {
        const afterDollar = findTextOffset(editor, "50$") + "50$".length;
        editor.commands.setTextSelection(afterDollar);
        pressEnter(editor);
        const saved = saveChecked(editor);
        assert.equal(saved.includes("\ufffc"), false);
        assert.equal(saved, "Seats cost $5 on the basic plan,\nor 50$\n\nper team.");
      } finally {
        editor.destroy();
      }
    }
    {
      const { editor } = createRealEditor("Seats cost \\$5[^1] or 50\\$ per team.\n\n[^1]: Basic tier.");
      try {
        const afterDollar = findTextOffset(editor, "50$") + "50$".length;
        editor.commands.setTextSelection(afterDollar);
        pressEnter(editor);
        const saved = saveChecked(editor);
        assert.equal(saved.includes("\ufffc"), false);
        assert.equal(saved, "Seats cost \\$5[^1] or 50\\$\n\nper team.\n\n[^1]: Basic tier.");
      } finally {
        editor.destroy();
      }
    }
    {
      const { editor } = createRealEditor("| A | B |\n| --- | --- |\n| 2 items | ok |");
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "2 items"));
        typeText(editor, "$x$");
        pressEnter(editor);
        assert.equal(saveChecked(editor), "| A | B |\n| --- | --- |\n| $x$2 items | ok |");
      } finally {
        editor.destroy();
      }
    }
    {
      const { editor } = createRealEditor("Ref[^1].\n\n[^1]: 2 items");
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "2 items"));
        typeText(editor, "$x$");
        pressEnter(editor);
        assert.equal(saveChecked(editor), "Ref[^1].\n\n[^1]: $x$2 items");
      } finally {
        editor.destroy();
      }
    }

    // Inside a code block, typing [[home]] and $x^2$ must remain literal code text.
    {
      const { editor } = createRealEditor("```txt\n\n```");
      try {
        editor.commands.setTextSelection(1);
        typeText(editor, "[[home]] $x^2$ ");
        assert.equal(saveChecked(editor), "```txt\n[[home]] $x^2$ \n```");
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

test("view.pasteText, view.pasteHTML (spreadsheet, row-span, list-in-cell fallback), plain multi-line text, and VS Code Markdown paste save cleanly (C83.3, C86.3, C89, C90.2, C91.5, C91.6)", () => {
  withJsdom(() => {
    // 1. Plain-text Markdown paste via real `view.pasteText`
    {
      const { editor } = createRealEditor("Last one.");
      try {
        const endPos = findTextOffset(editor, "Last one.") + "Last one.".length;
        editor.commands.setTextSelection(endPos);
        const pastedMd = "# Pasted heading\n\n- item **bold**\n- [[roadmap]]\n\n| A | B |\n| --- | --- |\n| 1 | 2 |";
        editor.view.pasteText(pastedMd);
        assert.equal(saveChecked(editor), `Last one.\n\n${pastedMd}`);

        // Raw HTML stays out of Markdown paste (returns null so it pastes as plain text).
        assert.equal(parsePlainTextMarkdownForPaste("<div>raw</div>", editor.schema), null);
        // Inside a code block, Markdown paste returns null so code stays literal.
        assert.equal(
          parsePlainTextMarkdownForPaste("# Heading", editor.schema, { isInCodeBlock: true }),
          null,
        );
      } finally {
        editor.destroy();
      }
    }

    // 2. Plain multi-line text without Markdown markup pastes as separate paragraphs (C91.5).
    {
      const { editor } = createRealEditor("");
      try {
        editor.commands.setTextSelection(1);
        editor.view.pasteText("Alice\nBob\nCarol");
        assert.equal(saveChecked(editor), "Alice\n\nBob\n\nCarol");
      } finally {
        editor.destroy();
      }
    }

    // 3. Headerless spreadsheet HTML table via real `view.pasteHTML` promotes first row to header (C89).
    {
      const notices = [];
      const { editor } = createRealEditor("", { onPasteNotice: msg => notices.push(msg) });
      try {
        editor.commands.setTextSelection(1);
        editor.view.pasteHTML(
          "<table><tr><td>Name</td><td>Role</td></tr><tr><td>Ann</td><td>Lead</td></tr></table>",
        );
        assert.equal(
          saveChecked(editor),
          "| Name | Role |\n| --- | --- |\n| Ann | Lead |",
        );
        assert.deepEqual(notices, []);
      } finally {
        editor.destroy();
      }
    }

    // 4. Row-span & col-span HTML table via real `view.pasteHTML` preserves column alignment (C89).
    {
      const notices = [];
      const { editor } = createRealEditor("", { onPasteNotice: msg => notices.push(msg) });
      try {
        editor.commands.setTextSelection(1);
        editor.view.pasteHTML(
          "<table><tr><th>H1</th><th>H2</th></tr><tr><td rowspan='2'>A</td><td>B</td></tr><tr><td>C</td></tr></table>",
        );
        assert.equal(
          saveChecked(editor),
          "| H1 | H2 |\n| --- | --- |\n| A | B |\n|  | C |",
        );
        assert.deepEqual(notices, []);
      } finally {
        editor.destroy();
      }
    }

    // 5. Colspan header + rowspan body table normalizes cleanly and saves (C86.3, C89).
    {
      const { editor } = createRealEditor("");
      try {
        const wrapper = document.createElement("div");
        wrapper.innerHTML =
          "<table><tr><th colspan='2'>H1</th></tr><tr><td rowspan='2'>A</td><td>B</td></tr></table>";
        const rawSlice = PMDOMParser.fromSchema(editor.schema).parseSlice(wrapper);
        const cleanSlice = normalizePastedSlice(rawSlice, editor.schema);
        editor.view.dispatch(editor.state.tr.replaceSelection(cleanSlice));
        assert.equal(saveChecked(editor), "| H1 |  |\n| --- | --- |\n| A | B |");
      } finally {
        editor.destroy();
      }
    }

    // 6. C93: Multi-paragraph (Docs/Word), multi-div, list, heading, and code-block table cells
    // flatten cleanly into one cell per column with no column shift or table split.
    {
      const notices = [];
      const { editor } = createRealEditor("", { onPasteNotice: msg => notices.push(msg) });
      try {
        editor.commands.setTextSelection(1);
        editor.view.pasteHTML(
          "<table><tr><td><p>Name</p></td><td><p>Role</p></td></tr><tr><td><p>Ann</p><p>Smith</p></td><td><p>Lead</p></td></tr></table>",
        );
        assert.equal(
          saveChecked(editor),
          "| Name | Role |\n| --- | --- |\n| Ann Smith | Lead |",
        );
        assert.deepEqual(notices, []);
      } finally {
        editor.destroy();
      }
    }
    {
      const notices = [];
      const { editor } = createRealEditor("", { onPasteNotice: msg => notices.push(msg) });
      try {
        editor.commands.setTextSelection(1);
        editor.view.pasteHTML(
          "<table><tr><td><div>Name</div></td><td><div>Role</div></td></tr><tr><td><div>Ann</div><div>Smith</div></td><td><div>Lead</div></td></tr></table>",
        );
        assert.equal(
          saveChecked(editor),
          "| Name | Role |\n| --- | --- |\n| Ann Smith | Lead |",
        );
        assert.deepEqual(notices, []);
      } finally {
        editor.destroy();
      }
    }
    {
      const notices = [];
      const { editor } = createRealEditor("", { onPasteNotice: msg => notices.push(msg) });
      try {
        editor.commands.setTextSelection(1);
        editor.view.pasteHTML(
          "<table><tr><th>H1</th><th>H2</th></tr><tr><td><ul><li>a</li><li>b</li></ul></td><td>ok</td></tr></table>",
        );
        assert.equal(saveChecked(editor), "| H1 | H2 |\n| --- | --- |\n| a; b | ok |");
        assert.deepEqual(notices, []);
      } finally {
        editor.destroy();
      }
    }
    {
      const notices = [];
      const { editor } = createRealEditor("", { onPasteNotice: msg => notices.push(msg) });
      try {
        editor.commands.setTextSelection(1);
        editor.view.pasteHTML(
          "<table><tr><th>H1</th><th>H2</th></tr><tr><td><h3>Title</h3><p>Body</p></td><td><pre><code>let x = 1;\nlet y = 2;</code></pre></td></tr></table>",
        );
        assert.equal(
          saveChecked(editor),
          "| H1 | H2 |\n| --- | --- |\n| Title Body | `let x = 1; let y = 2;` |",
        );
        assert.deepEqual(notices, []);
      } finally {
        editor.destroy();
      }
    }

    // 7. C92: Pasting cells inside a table (from spreadsheet HTML or copied table cells)
    // overwrites target cells via prosemirror-tables, and web tables with <caption> save cleanly.
    {
      const notices = [];
      const { editor } = createRealEditor("| A | B |\n| --- | --- |\n| 1 | 2 |", {
        onPasteNotice: msg => notices.push(msg),
      });
      try {
        editor.commands.setTextSelection(findTextOffset(editor, "1") + 1);
        editor.view.pasteHTML("<table><tr><td>X</td><td>Y</td></tr></table>");
        assert.equal(saveChecked(editor), "| A | B |\n| --- | --- |\n| X | Y |");
        assert.deepEqual(notices, []);
      } finally {
        editor.destroy();
      }
    }
    {
      const notices = [];
      const md = "| a | b |\n| --- | --- |\n| one | two |\n| three | four |\n| five | six |";
      const { editor } = createRealEditor(md, { onPasteNotice: msg => notices.push(msg) });
      try {
        const cells = findTableCells(editor);
        // Copy two body cells ("one", "two") and paste into "five".
        const sel2 = CellSelection.create(editor.state.doc, cells[2].pos, cells[3].pos);
        editor.view.dispatch(editor.state.tr.setSelection(sel2));
        const ser2 = editor.view.serializeForClipboard(editor.state.selection.content());
        editor.commands.setTextSelection(findTextOffset(editor, "five"));
        editor.view.pasteHTML(ser2.dom.innerHTML);
        assert.equal(
          saveChecked(editor),
          "| a | b |\n| --- | --- |\n| one | two |\n| three | four |\n| one | two |",
        );
        assert.deepEqual(notices, []);

        // Copy four cells ("one".."four") and paste into row 3 (overwrites row 3 and adds row 4).
        const cellsAfter = findTableCells(editor);
        const sel4 = CellSelection.create(editor.state.doc, cellsAfter[2].pos, cellsAfter[5].pos);
        editor.view.dispatch(editor.state.tr.setSelection(sel4));
        const ser4 = editor.view.serializeForClipboard(editor.state.selection.content());
        editor.commands.setTextSelection(cellsAfter[6].pos + 2);
        editor.view.pasteHTML(ser4.dom.innerHTML);
        assert.equal(
          saveChecked(editor),
          "| a | b |\n| --- | --- |\n| one | two |\n| three | four |\n| one | two |\n| three | four |",
        );

        // Copy two header cells ("a", "b") and paste into a body row (stays valid body cells).
        const cellsHeader = findTableCells(editor);
        const selH = CellSelection.create(editor.state.doc, cellsHeader[0].pos, cellsHeader[1].pos);
        editor.view.dispatch(editor.state.tr.setSelection(selH));
        const serH = editor.view.serializeForClipboard(editor.state.selection.content());
        editor.commands.setTextSelection(cellsHeader[8].pos + 2);
        editor.view.pasteHTML(serH.dom.innerHTML);
        assert.equal(
          saveChecked(editor),
          "| a | b |\n| --- | --- |\n| one | two |\n| three | four |\n| one | two |\n| a | b |",
        );

        // C98.1: Downward CellSelection from the first header cell to the last
        // cell pasted with 4 rows over a 5-row table tiles row 4 into body row 5
        // while keeping row 0 as header cells and all later rows as body cells.
        const allCells = findTableCells(editor);
        const selAllDown = CellSelection.create(
          editor.state.doc,
          allCells[0].pos,
          allCells[allCells.length - 1].pos,
        );
        editor.view.dispatch(editor.state.tr.setSelection(selAllDown));
        editor.view.pasteHTML(
          "<table><tr><td>H1</td><td>H2</td></tr><tr><td>R1A</td><td>R1B</td></tr><tr><td>R2A</td><td>R2B</td></tr><tr><td>R3A</td><td>R3B</td></tr></table>",
        );
        assert.equal(
          saveChecked(editor),
          "| H1 | H2 |\n| --- | --- |\n| R1A | R1B |\n| R2A | R2B |\n| R3A | R3B |\n| H1 | H2 |",
        );
        assert.deepEqual(notices, []);
      } finally {
        editor.destroy();
      }
    }
    {
      // C98.1: Downward CellSelection over a 4-row table pasted with 4 rows.
      const notices = [];
      const { editor } = createRealEditor(
        "| Name | Role |\n| --- | --- |\n| Ann | Lead |\n| Bob | Ops |\n| Cara | QA |",
        { onPasteNotice: msg => notices.push(msg) },
      );
      try {
        const allCells = findTableCells(editor);
        const selAllDown = CellSelection.create(
          editor.state.doc,
          allCells[0].pos,
          allCells[allCells.length - 1].pos,
        );
        editor.view.dispatch(editor.state.tr.setSelection(selAllDown));
        editor.view.pasteHTML(
          "<table><tr><td>H1</td><td>H2</td></tr><tr><td>R1A</td><td>R1B</td></tr><tr><td>R2A</td><td>R2B</td></tr><tr><td>R3A</td><td>R3B</td></tr></table>",
        );
        assert.equal(
          saveChecked(editor),
          "| H1 | H2 |\n| --- | --- |\n| R1A | R1B |\n| R2A | R2B |\n| R3A | R3B |",
        );
        assert.deepEqual(notices, []);
      } finally {
        editor.destroy();
      }
    }
    {
      // C98.1: A text selection starting in a paragraph above a table and ending
      // in a body cell still produces a valid table after pasting cells.
      const notices = [];
      const { editor } = createRealEditor("Intro\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |", {
        onPasteNotice: msg => notices.push(msg),
      });
      try {
        const startPos = findTextOffset(editor, "Intro");
        const endPos = findTextOffset(editor, "1") + 1;
        editor.commands.setTextSelection({ from: startPos, to: endPos });
        editor.view.pasteHTML("<table><tr><td>X</td><td>Y</td></tr></table>");
        const saved = saveChecked(editor);
        assert.ok(saved.includes("| X | Y |"), `Expected pasted row in table, got:\n${saved}`);
        assert.deepEqual(notices, []);
      } finally {
        editor.destroy();
      }
    }
    {
      // C97: Pasted HTML inline code and identifiers keep underscores, stars, tildes,
      // and backticks verbatim (TipTap Markdown paste rules never rewrite pasted HTML).
      const notices = [];
      const { editor } = createRealEditor("", { onPasteNotice: msg => notices.push(msg) });
      try {
        editor.commands.setTextSelection(1);
        editor.view.pasteHTML(
          "<p>Python calls <code>__init__</code> when <code>__name__ == '__main__'</code>; shell: <code>echo `date`</code>.</p>",
        );
        assert.equal(
          saveChecked(editor),
          "Python calls `__init__` when `__name__ == '__main__'`; shell: `` echo `date` ``.",
        );
        assert.deepEqual(notices, []);
      } finally {
        editor.destroy();
      }
    }
    {
      const { editor } = createRealEditor("");
      try {
        editor.commands.setTextSelection(1);
        editor.view.pasteHTML(
          "<p>The file __init__.py and the name my_var_name stay as they are: <code>_private_</code> <code>**kwargs**</code> <code>~~old~~</code>.</p>",
        );
        assert.equal(
          saveChecked(editor),
          "The file \\_\\_init\\_\\_.py and the name my_var_name stay as they are: `_private_` `**kwargs**` `~~old~~`.",
        );
      } finally {
        editor.destroy();
      }
    }
    {
      const { editor } = createRealEditor("");
      try {
        editor.commands.setTextSelection(1);
        editor.view.pasteHTML(
          "<table><tr><th>Cmd</th><th>Note</th></tr><tr><td><pre><code>echo `date`</code></pre></td><td>ok</td></tr></table>",
        );
        assert.equal(
          saveChecked(editor),
          "| Cmd | Note |\n| --- | --- |\n| `` echo `date` `` | ok |",
        );
      } finally {
        editor.destroy();
      }
    }
    {
      const notices = [];
      const { editor } = createRealEditor("", { onPasteNotice: msg => notices.push(msg) });
      try {
        editor.commands.setTextSelection(1);
        editor.view.pasteHTML(
          "<table><caption>Population</caption><tbody><tr><th>City</th><th>People</th></tr><tr><td>A</td><td>10</td></tr></tbody></table>",
        );
        assert.equal(
          saveChecked(editor),
          "Population\n\n| City | People |\n| --- | --- |\n| A | 10 |",
        );
        assert.deepEqual(notices, []);
      } finally {
        editor.destroy();
      }
    }

    // 8. Unsaveable HTML paste falls back to plain text, emits the notice, and a later valid paste clears it (C89, C94.4).
    {
      let currentNotice = "";
      const { editor } = createRealEditor("Last one", {
        onPasteNotice: msg => {
          currentNotice = msg;
        },
      });
      try {
        const endPos = findTextOffset(editor, "Last one") + "Last one".length;
        editor.commands.setTextSelection(endPos);
        editor.view.pasteHTML("<strong>.</strong>");
        assert.equal(saveChecked(editor), "Last one.");
        assert.equal(currentNotice, PASTE_PLAIN_TEXT_FALLBACK_NOTICE);

        // Subsequent valid paste clears the stale fallback notice immediately.
        const nextEnd = findTextOffset(editor, "Last one.") + "Last one.".length;
        editor.commands.setTextSelection(nextEnd);
        editor.view.pasteHTML("<em>ok</em>");
        assert.equal(saveChecked(editor), "Last one.*ok*");
        assert.equal(currentNotice, "");
      } finally {
        editor.destroy();
      }
    }

    // 9. VS Code Markdown clipboard (`vscode-editor-data` with HTML + plain text) pastes as Markdown (C91.6).
    {
      const { editor } = createRealEditor("");
      try {
        editor.commands.setTextSelection(1);
        const fakeData = {
          "text/html": "<div style='font-family:monospace'># From VS Code</div>",
          "text/plain": "# From VS Code\n\n- **Bold** item",
          "vscode-editor-data": JSON.stringify({ mode: "markdown" }),
        };
        const evt = new ClipboardEvent("paste", {
          clipboardData: { getData: type => fakeData[type] || "" },
        });
        editor.view.pasteHTML(fakeData["text/html"], evt);
        assert.equal(saveChecked(editor), "# From VS Code\n\n- **Bold** item");
      } finally {
        editor.destroy();
      }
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

test("createKnowledgeExtensions alone blocks paste-rule rewrites without enablePasteRules option (C102)", () => {
  withJsdom(() => {
    const host = document.createElement("div");
    document.body.appendChild(host);
    const editor = new Editor({
      element: host,
      extensions: createKnowledgeExtensions(),
      content: checkVisualEditorFidelity("").doc,
    });
    try {
      editor.commands.setTextSelection(1);
      editor.view.pasteHTML(
        "<p>Keep <code>~~old~~</code>, ~~gone~~, <code>__init__</code>, and https://example.test literal.</p>",
      );
      const serialized = JSON.stringify(editor.getJSON());
      assert.equal(serialized.includes('"type":"strike"'), false, "Paste rules must not add strike mark");
      assert.equal(serialized.includes('"type":"link"'), false, "Paste rules must not auto-link pasted URL");
      assert.equal(
        saveChecked(editor),
        "Keep `~~old~~`, \\~\\~gone\\~\\~, `__init__`, and https://example.test literal.",
      );
    } finally {
      editor.destroy();
    }
  });
});
