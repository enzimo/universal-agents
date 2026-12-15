import test from "node:test";
import assert from "node:assert/strict";
import createDOMPurify from "dompurify";
import { JSDOM } from "jsdom";

import {
  LINK_REL,
  MERMAID_CONFIG,
  isSafeImageSrc,
  isSafeLinkHref,
  prepareMermaidSource,
  renderMarkdownToSafeHtml,
  renderMathToHtml,
  sanitizeHtml,
  sanitizeSvg,
} from "../src/markdown/index.mjs";

const { window } = new JSDOM("");
const dompurify = createDOMPurify(window);

test("URL and image allowlists block active schemes and external images (C03)", () => {
  assert.equal(isSafeLinkHref("https://example.test/page"), true);
  assert.equal(isSafeLinkHref("http://example.test/page"), true);
  assert.equal(isSafeLinkHref("mailto:ops@example.test"), true);
  assert.equal(isSafeLinkHref("/knowledge"), true);
  assert.equal(isSafeLinkHref("#section-1"), true);

  assert.equal(isSafeLinkHref("javascript:alert(1)"), false);
  assert.equal(isSafeLinkHref("  JaVaScRiPt:alert(1)"), false);
  assert.equal(isSafeLinkHref("java\tscript:alert(1)"), false);
  assert.equal(isSafeLinkHref("vbscript:msgbox(1)"), false);
  assert.equal(isSafeLinkHref("data:text/html,<script>alert(1)</script>"), false);
  assert.equal(isSafeLinkHref("//evil.example/x"), false);
  assert.equal(isSafeLinkHref("/\\evil.example/x"), false);
  assert.equal(isSafeLinkHref("\\\\evil.example/x"), false);

  assert.equal(isSafeImageSrc("data:image/png;base64,iVBORw0KGgo="), true);
  assert.equal(isSafeImageSrc("blob:https://app.example/1234"), true);
  assert.equal(isSafeImageSrc("/knowledge-assets/icon.png"), false);
  assert.equal(isSafeImageSrc("/api/web-chat/status"), false);
  assert.equal(isSafeImageSrc("diagram.png"), false);
  assert.equal(isSafeImageSrc("https://evil.example/tracker.png"), false);
  assert.equal(isSafeImageSrc("data:image/svg+xml;base64,PHN2Zz4="), false);
  assert.equal(isSafeImageSrc("javascript:alert(1)"), false);
  assert.equal(isSafeImageSrc("/\\evil.example/pixel.png"), false);
});

test("sanitizeHtml strips scripts, style/class/id, form controls, event handlers, and unsafe URLs (C03)", () => {
  const hostile = [
    '<script>alert("xss")</script>',
    '<style>body{display:none}</style>',
    '<iframe src="https://evil.example"></iframe>',
    '<div style="position:fixed;inset:0" class="workspace-overlay" id="app-root" onclick="alert(1)">',
    '<form action="/steal"><input type="checkbox" checked><button>Fake Publish</button><textarea>x</textarea></form>',
    '<a href="javascript:alert(1)">Bad Link</a>',
    '<a href="https://example.test/ok">Good Link</a>',
    '<img src="https://evil.example/track.png" alt="tracker">',
    '<img src="data:image/svg+xml;base64,PHN2ZyBvbmxvYWQ9YWxlcnQoMSk+PC9zdmc+" alt="svg">',
    '<img src="data:image/png;base64,iVBORw0KGgo=" alt="safe">',
    "</div>",
  ].join("");

  const clean = sanitizeHtml(hostile, dompurify);
  assert.ok(!clean.includes("<script"));
  assert.ok(!clean.includes("<style"));
  assert.ok(!clean.includes("<iframe"));
  assert.ok(!clean.includes("<form"));
  assert.ok(!clean.includes("<input"));
  assert.ok(!clean.includes("<button"));
  assert.ok(!clean.includes("<textarea"));
  assert.ok(!clean.includes("style="));
  assert.ok(!clean.includes("class="));
  assert.ok(!clean.includes("id="));
  assert.ok(!clean.includes("onclick"));
  assert.ok(!clean.includes("javascript:"));
  assert.ok(!clean.includes("evil.example"));
  assert.ok(!clean.includes("image/svg+xml"));
  assert.ok(clean.includes(`href="https://example.test/ok"`));
  assert.ok(clean.includes(`rel="${LINK_REL}"`));
  assert.ok(clean.includes('src="data:image/png;base64,iVBORw0KGgo="'));
});

test("renderMarkdownToSafeHtml escapes raw HTML, blocks XSS links, and renders safe KaTeX after sanitization (C03)", () => {
  const hostileMarkdown = [
    "# Security Check",
    "",
    '<script>alert("xss")</script>',
    '<div style="position:fixed" class="fake-ui" id="root"><button>Fake</button></div>',
    '<img src=x onerror="alert(1)">',
    "",
    "[Evil](javascript:alert(1)) and [Safe](https://example.test/guide)",
    "",
    "![Tracker](https://evil.example/pixel.png)",
    "",
    "- [x] Task with zero input elements",
    "",
    "Math: $a^2 + b^2 = c^2$ and blocked macro $\\href{javascript:alert(1)}{click}$ and $\\htmlStyle{color:red}{styled}$.",
    "",
    "Link: [[release-process|Release]] and [[missing-page]].",
  ].join("\n");

  const result = renderMarkdownToSafeHtml(hostileMarkdown, {
    sourceSpace: "team",
    knownLinks: [
      { written: "release-process", space: "team", page: "release-process", exists: true },
      { written: "missing-page", space: "team", page: "missing-page", exists: false },
    ],
    dompurify,
  });

  // Parse rendered HTML in a real DOM to prove zero executable tags, controls, styles, or XSS links.
  const renderedDoc = new JSDOM(`<body>${result.html}</body>`).window.document;
  assert.equal(renderedDoc.querySelectorAll("script, iframe, object, embed, style, form, input, button, img").length, 0);

  for (const el of renderedDoc.querySelectorAll("*")) {
    for (const attr of Array.from(el.attributes)) {
      assert.ok(!/^on/i.test(attr.name), `Unexpected event handler attribute: ${attr.name}`);
      if (!el.closest("[data-math-mode]")) {
        assert.notEqual(attr.name, "style", `Unexpected style outside KaTeX on <${el.tagName}>`);
        assert.notEqual(attr.name, "class", `Unexpected class outside KaTeX on <${el.tagName}>`);
        assert.notEqual(attr.name, "id", `Unexpected id outside KaTeX on <${el.tagName}>`);
      }
    }
  }
  const anchors = Array.from(renderedDoc.querySelectorAll("a"));
  assert.equal(anchors.length, 1);
  assert.equal(anchors[0].getAttribute("href"), "https://example.test/guide");
  assert.equal(anchors[0].getAttribute("rel"), LINK_REL);

  // Raw HTML stays escaped text; task lists use data-task-checked; wikilinks resolve exists.
  assert.ok(result.html.includes("&lt;script&gt;"));
  assert.ok(result.html.includes('data-task-checked="true"'));
  assert.ok(result.html.includes('data-wikilink-slug="release-process" data-wikilink-exists="true"'));
  assert.ok(result.html.includes('data-wikilink-slug="missing-page" data-wikilink-exists="false"'));

  // KaTeX hydrated after sanitization; trust:false blocked \href and \htmlStyle.
  assert.ok(renderedDoc.querySelector(".katex") !== null);
  assert.equal(renderedDoc.querySelectorAll('[style*="color:red"]').length, 0);
});

test("KaTeX trust:false blocks active LaTeX macros directly (C03)", () => {
  const html = renderMathToHtml("\\href{javascript:alert(1)}{click} + \\htmlClass{evil}{x} + \\htmlId{root}{y}");
  const doc = new JSDOM(`<body>${html}</body>`).window.document;
  assert.equal(doc.querySelectorAll("a").length, 0);
  assert.equal(doc.querySelectorAll("[href]").length, 0);
  assert.equal(doc.querySelectorAll(".evil").length, 0);
  assert.equal(doc.querySelectorAll("#root").length, 0);
});

test("Mermaid config, leading-directive stripping, and SVG sanitization enforce strict safety (C04)", () => {
  assert.equal(MERMAID_CONFIG.startOnLoad, false);
  assert.equal(MERMAID_CONFIG.securityLevel, "strict");
  assert.equal(MERMAID_CONFIG.htmlLabels, false);
  assert.equal(MERMAID_CONFIG.flowchart.htmlLabels, false);
  assert.equal(MERMAID_CONFIG.suppressErrorRendering, true);

  const rawWithDirectives = [
    "---",
    "title: Release flow",
    "config:",
    "  securityLevel: loose",
    "---",
    "%%{init: {'securityLevel': 'loose', 'theme': 'base'}}%%",
    "flowchart LR",
    '  A["Click to inspect href"] --> B["Init step"]',
  ].join("\n");

  const renderCopy = prepareMermaidSource(rawWithDirectives);
  assert.ok(!renderCopy.includes("securityLevel"));
  assert.ok(!renderCopy.includes("%%{init"));
  // Diagram title in YAML front-matter is preserved while `config:` is removed (C58).
  assert.ok(renderCopy.includes("title: Release flow"));
  // Legitimate diagram labels containing "Click", "href", and "Init" stay untouched!
  assert.ok(renderCopy.includes('A["Click to inspect href"] --> B["Init step"]'));

  // Title-only front-matter stays completely intact.
  const titledOnly = "---\ntitle: Architecture\n---\nflowchart TD\n  A --> B";
  assert.equal(prepareMermaidSource(titledOnly), titledOnly);

  // Quoted and flow-style `config:` front-matter variants are stripped too (C63).
  for (const variant of [
    '---\ntitle: Quoted\n"config":\n  securityLevel: loose\n---\nflowchart TD\n  A --> B',
    "---\ntitle: SingleQuoted\n'config':\n  securityLevel: loose\n---\nflowchart TD\n  A --> B",
    "---\n{title: Inline, config: {securityLevel: loose}}\n---\nflowchart TD\n  A --> B",
  ]) {
    const cleaned = prepareMermaidSource(variant);
    assert.ok(!cleaned.includes("securityLevel"), `config leaked for variant: ${cleaned}`);
    assert.ok(cleaned.includes("flowchart TD\n  A --> B"));
  }

  const hostileSvg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" onload="alert(1)">',
    "<script>alert(1)</script>",
    '<foreignObject width="50" height="50"><body xmlns="http://www.w3.org/1999/xhtml"><img src=x onerror=alert(1)></body></foreignObject>',
    '<a xlink:href="javascript:alert(1)"><text x="10" y="20" onclick="alert(1)">Node Label</text></a>',
    '<g><rect width="40" height="20"/><path d="M0 0 L10 10"/></g>',
    "</svg>",
  ].join("");

  const cleanSvg = sanitizeSvg(hostileSvg, dompurify);
  const svgDoc = new JSDOM(`<body>${cleanSvg}</body>`).window.document;
  assert.equal(svgDoc.querySelectorAll("script, foreignObject, iframe, object, embed, animate, set").length, 0);
  for (const el of svgDoc.querySelectorAll("*")) {
    for (const attr of Array.from(el.attributes)) {
      assert.ok(!/^on/i.test(attr.name), `Unexpected SVG event attribute: ${attr.name}`);
      if (attr.name === "href" || attr.name === "xlink:href") {
        assert.ok(!attr.value.toLowerCase().includes("javascript:"));
      }
    }
  }
  assert.ok(svgDoc.querySelector("rect") !== null);
  assert.ok(svgDoc.querySelector("path") !== null);
  assert.equal(svgDoc.querySelector("text")?.textContent, "Node Label");
});

test("Mermaid strips mid-diagram/assembled/unclosed %%{init}%% directives, preserves safe @{...} blocks, protects secure keys, and strips SVG images / adds link rel (F7, F15, C114)", () => {
  for (const key of ["themeCSS", "fontFamily", "altFontFamily", "flowchart"]) {
    assert.ok(MERMAID_CONFIG.secure.includes(key), `Expected MERMAID_CONFIG.secure to include ${key}`);
  }

  const midDirectiveAndSafeMeta = [
    "flowchart LR",
    '  %%{init: {"themeCSS": "body { display: none; }", "fontFamily": "Evil"}}%%',
    '  %%%%{x}%%{init: {"look": "handDrawn"}}%%',
    '  %%@{img}{init: {"look": "handDrawn"}}%%',
    '  C@{ shape: rect, label: "Resize img tool" } --> D["Literal img: ok"]',
    '%%{init: {"look": "handDrawn"}',
  ].join("\n");

  const cleaned = prepareMermaidSource(midDirectiveAndSafeMeta);
  assert.ok(!cleaned.includes("themeCSS"), `Mid-diagram directive leaked: ${cleaned}`);
  assert.ok(!cleaned.includes("%%{"), `Directive marker leaked or reassembled: ${cleaned}`);
  // C114: Comment line starting with `%%@{img}` is never rewritten into a live `%%{init:...}%%` directive.
  assert.ok(
    cleaned.includes('%%@{img}{init: {"look": "handDrawn"}}%%'),
    `Expected comment line left harmless rather than rewritten into a directive: ${cleaned}`,
  );
  // C114: Safe `@{...}` node labels containing the word "img" stay untouched.
  assert.ok(
    cleaned.includes('C@{ shape: rect, label: "Resize img tool" }'),
    `Expected safe metadata with "img" in label preserved verbatim: ${cleaned}`,
  );
  assert.ok(cleaned.includes('D["Literal img: ok"]'), `Expected plain label untouched: ${cleaned}`);

  // C109: Multi-line @{...} metadata stays byte-for-byte identical so YAML indentation stays valid.
  const multiLineSafe = [
    "flowchart TD",
    "  A@{",
    "    shape: rect",
    '    label: "Multi line node"',
    "  }",
    "  B@{",
    "    label: a{b",
    "  }",
    "  A --> B",
  ].join("\n");
  assert.equal(prepareMermaidSource(multiLineSafe), multiLineSafe);

  // Unclosed trailing %%{init: ... directive is stripped cleanly (C112).
  const unclosedDirective = 'flowchart LR\nA-->B\n%%{init: {"look": "handDrawn"}';
  const cleanedUnclosed = prepareMermaidSource(unclosedDirective);
  assert.ok(!cleanedUnclosed.includes("%%{") && !cleanedUnclosed.includes("handDrawn"));
  assert.equal(cleanedUnclosed, "flowchart LR\nA-->B");

  // Assembled directive ahead of YAML front matter cannot hide a `config:` block.
  const assembledBeforeFrontMatter = [
    '%%%%{x}%%{init: {"look": "handDrawn"}}%%',
    "---",
    "title: Kept Title",
    "config:",
    "  securityLevel: loose",
    "---",
    "flowchart TD",
    "  A --> B",
  ].join("\n");
  const cleanedFront = prepareMermaidSource(assembledBeforeFrontMatter);
  assert.ok(!cleanedFront.includes("handDrawn") && !cleanedFront.includes("securityLevel"));
  assert.ok(!cleanedFront.includes("%%{"));
  assert.ok(cleanedFront.includes("title: Kept Title"));
  assert.ok(cleanedFront.includes("flowchart TD\n  A --> B"));

  const svgWithImagesAndLinks = [
    '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">',
    '<image href="https://evil.example/pixel.png" width="10" height="10"/>',
    '<defs><filter id="f"><feImage xlink:href="https://evil.example/f.png"/></filter></defs>',
    '<a href="https://example.test/docs"><text>External Docs</text></a>',
    '<a href="#local-node"><text>Internal</text></a>',
    "</svg>",
  ].join("");

  const cleanSvg = sanitizeSvg(svgWithImagesAndLinks, dompurify);
  const svgDoc = new JSDOM(`<body>${cleanSvg}</body>`).window.document;
  assert.equal(svgDoc.querySelectorAll("image, feImage").length, 0);
  assert.ok(!cleanSvg.includes("evil.example"));
  const anchors = Array.from(svgDoc.querySelectorAll("a"));
  assert.equal(anchors.length, 2);
  assert.equal(anchors[0].getAttribute("href"), "https://example.test/docs");
  assert.equal(anchors[0].getAttribute("rel"), LINK_REL);
  assert.equal(anchors[1].getAttribute("href"), "#local-node");
  assert.equal(anchors[1].getAttribute("rel"), null);

  // F15: root-relative image paths like /api/web-chat/status render as placeholder text, never <img>.
  const imgProbe = renderMarkdownToSafeHtml("![Status](/api/web-chat/status)", { dompurify });
  const imgDoc = new JSDOM(`<body>${imgProbe.html}</body>`).window.document;
  assert.equal(imgDoc.querySelectorAll("img").length, 0);
  assert.ok(imgDoc.body.textContent.includes("[Image: Status]"));
});

test("prepareMermaidSource stays linear on adversarial unclosed/nested %%{ directives and leading blanks (C113, C114)", () => {
  const craftedCases = [
    ["180KB unclosed %%{ directives", "%%{".repeat(60000)],
    ["210KB assembled % + {x}%% directives", `${"%".repeat(60000)}${"{x}%%".repeat(30000)}flowchart LR\nA-->B`],
    ["200KB leading blank lines", `${"\n".repeat(200000)}flowchart LR\nA-->B`],
    ["360KB repeated @ + {img}", `flowchart LR\nA${"@".repeat(60000)}${"{img}".repeat(60000)}`],
  ];

  for (const [label, source] of craftedCases) {
    const start = performance.now();
    const cleaned = prepareMermaidSource(source);
    const elapsedMs = performance.now() - start;
    assert.ok(elapsedMs < 1000, `Expected linear runtime (<1s) for ${label}, took ${elapsedMs.toFixed(0)}ms`);
    assert.ok(!cleaned.includes("%%{"), `Directive marker survived for ${label}`);
  }
});

test("raster data: images render safely in reader while data: links and SVG data: images stay blocked (C58)", () => {
  const md = [
    "![Pixel](data:image/png;base64,iVBORw0KGgo=)",
    "",
    "![SvgBlocked](data:image/svg+xml;base64,PHN2Zz4=)",
    "",
    "[NotALink](data:image/png;base64,iVBORw0KGgo=)",
  ].join("\n");

  const rendered = renderMarkdownToSafeHtml(md, { dompurify });
  const dom = new JSDOM(`<body>${rendered.html}</body>`).window.document;
  const imgs = Array.from(dom.querySelectorAll("img"));
  assert.equal(imgs.length, 1);
  assert.equal(imgs[0].getAttribute("src"), "data:image/png;base64,iVBORw0KGgo=");
  assert.equal(imgs[0].getAttribute("alt"), "Pixel");
  assert.equal(dom.querySelectorAll("a").length, 0);
});

test("reader shows placeholder for blob: images and renders matched, deduplicated footnotes (C63)", () => {
  const md = [
    "Diagram: ![Flow](blob:https://app.example/1234)",
    "",
    "Claim B[^b], claim A[^a], and missing[^none].",
    "",
    "[^a]: First definition of A.",
    "[^b]: Definition of B.",
    "[^a]: Duplicate definition of A ignored.",
  ].join("\n");

  const rendered = renderMarkdownToSafeHtml(md, { dompurify });
  const dom = new JSDOM(`<body>${rendered.html}</body>`).window.document;

  // blob: image renders placeholder text instead of disappearing.
  assert.equal(dom.querySelectorAll("img").length, 0);
  assert.ok(dom.body.textContent.includes("[Image: Flow]"));

  // Defined footnote refs link to `#fn-<id>`; undefined ref stays unlinked.
  const refA = dom.querySelector('sup[data-footnote-ref="a"] a');
  const refB = dom.querySelector('sup[data-footnote-ref="b"] a');
  const refMissing = dom.querySelector('sup[data-footnote-ref="none"]');
  assert.equal(refA?.getAttribute("href"), "#fn-a");
  assert.equal(refB?.getAttribute("href"), "#fn-b");
  assert.equal(refMissing?.querySelector("a"), null);

  // Footnotes list is an unnumbered <ul> showing `[id]` labels and deduplicating repeated ids.
  const items = Array.from(dom.querySelectorAll('section[data-footnotes="true"] ul li'));
  assert.equal(items.length, 2);
  assert.equal(items[0].getAttribute("data-footnote-def"), "a");
  assert.ok(items[0].textContent.includes("[a]") && items[0].textContent.includes("First definition of A."));
  assert.equal(items[1].getAttribute("data-footnote-def"), "b");
  assert.ok(items[1].textContent.includes("[b]") && items[1].textContent.includes("Definition of B."));
  assert.ok(!dom.body.textContent.includes("Duplicate definition of A"));
  // DOMPurify `id` ban stays intact.
  assert.equal(dom.querySelectorAll("[id]").length, 0);
});
