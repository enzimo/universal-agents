// Regression tests for chat_attachments.mjs and workflow_graph.mjs URL/DOM hardening.
import test from "node:test";
import assert from "node:assert/strict";

import {
  normalizeAttachmentPayload,
  renderAttachmentList,
  sanitizeAttachmentUrl,
} from "../assistant_gateway/onboarding_web/assets/chat_attachments.mjs";
import {
  drawConnections,
  graphColumns,
  renderWorkflowGraph,
  requestLineModel,
} from "../assistant_gateway/onboarding_web/assets/workflow_graph.mjs";
import { byClass, byTag, fakeDocument } from "./fake_dom.mjs";

const formatSize = (bytes) => `${Number(bytes || 0)} B`;

test("sanitizeAttachmentUrl allows safe schemes and relative paths and blocks dangerous URLs", () => {
  assert.equal(sanitizeAttachmentUrl("/api/web-chat/attachments/att_1"), "/api/web-chat/attachments/att_1");
  assert.equal(sanitizeAttachmentUrl("https://files.example.test/a.png"), "https://files.example.test/a.png");
  assert.equal(sanitizeAttachmentUrl("http://127.0.0.1:8080/a.png"), "http://127.0.0.1:8080/a.png");
  assert.equal(sanitizeAttachmentUrl("blob:https://app.test/1234"), "blob:https://app.test/1234");

  for (const unsafe of [
    "javascript:alert(1)",
    "  JAVASCRIPT:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "vbscript:msgbox(1)",
    "//evil.example/payload.png",
    "/\\evil.example/payload.png",
    "/api/file\r\nX-Injected: 1",
    "relative/without/leading-slash",
    "",
    null,
  ]) {
    assert.equal(sanitizeAttachmentUrl(unsafe), "", `expected empty for ${JSON.stringify(unsafe)}`);
  }
});

test("renderAttachmentList strips dangerous attachment URLs and falls back to non-link chip", () => {
  const doc = fakeDocument();
  const container = doc.createElement("div");
  doc.body.appendChild(container);

  const fallbackPayload = normalizeAttachmentPayload({
    attachment_id: "att_fallback",
    filename: "ok.png",
    content_type: "image/png",
    url: "javascript:alert(1)",
    preview_url: "/api/web-chat/attachments/att_fallback",
  });
  assert.equal(fallbackPayload.url, "/api/web-chat/attachments/att_fallback");

  renderAttachmentList(
    container,
    [
      {
        attachment_id: "att_xss_img",
        filename: "evil.png",
        content_type: "image/png",
        size_bytes: 42,
        url: "javascript:alert(1)",
      },
      {
        attachment_id: "att_xss_doc",
        filename: "evil.pdf",
        content_type: "application/pdf",
        size_bytes: 55,
        url: "data:text/html,<script>alert(1)</script>",
      },
      {
        attachment_id: "att_proto_rel",
        filename: "rel.txt",
        content_type: "text/plain",
        size_bytes: 10,
        url: "//evil.example/file.txt",
      },
    ],
    { document: doc, formatFileSize: formatSize }
  );

  // None of the unsafe attachments may become anchors or inline media tags.
  assert.equal(byTag(container, "a").length, 0);
  assert.equal(byTag(container, "img").length, 0);
  const chips = byClass(container, "message-file-attachment");
  assert.equal(chips.length, 3);
  for (const chip of chips) {
    assert.equal(chip.tagName, "SPAN");
    assert.equal(chip.href, undefined);
  }
});

test("workflow_graph rejects backslash-prefixed and control-char review_url values", () => {
  for (const unsafe of [
    "/\\evil.example/phish",
    "//evil.example/phish",
    "javascript:alert(1)",
    "/webchat?view=inbox\r\nSet-Cookie: a=1",
  ]) {
    const model = requestLineModel({
      request_id: "req_1",
      title: "Review",
      outcome: "pending",
      review_url: unsafe,
    });
    assert.equal(model.reviewUrl, "", `expected empty reviewUrl for ${JSON.stringify(unsafe)}`);
  }
});

test("workflow_graph handles cyclic dependencies, missing dependencies, and special step_id characters safely", () => {
  const cyclic = [
    { step_id: "a", depends_on: ["b"] },
    { step_id: "b", depends_on: ["a", "missing_step"] },
  ];
  const cols = graphColumns(cyclic);
  assert.equal(cols.flat().length, 2);

  const doc = fakeDocument();
  const prevDoc = globalThis.document;
  const prevRaf = globalThis.requestAnimationFrame;
  globalThis.document = doc;
  globalThis.requestAnimationFrame = () => 0;
  try {
    const map = doc.createElement("div");
    doc.body.appendChild(map);
    map.prepend = (...nodes) => {
      for (const node of nodes) {
        map.appendChild(node);
      }
    };
    map.scrollWidth = 400;
    map.scrollHeight = 200;
    map.scrollLeft = 0;
    map.getBoundingClientRect = () => ({ left: 0, top: 0, right: 400, bottom: 200, width: 400, height: 200 });
    const record = {
      steps: [
        {
          step_id: 'step"quoted',
          kind: "setup",
          title: "Quoted step",
          reason: "Test",
          success_criterion: "Done",
          state: "pending",
          depends_on: [],
        },
        {
          step_id: "step_next",
          kind: "setup",
          title: "Dependent step",
          reason: "Test",
          success_criterion: "Done",
          state: "pending",
          depends_on: ['step"quoted', "missing_dep"],
        },
      ],
    };
    renderWorkflowGraph(map, record, () => {});
    for (const node of byClass(map, "workflow-node")) {
      node.getBoundingClientRect = () => ({ left: 10, top: 10, right: 110, bottom: 50, width: 100, height: 40 });
    }
    assert.doesNotThrow(() => drawConnections(map));
    const svgs = byTag(map, "svg");
    assert.equal(svgs.length, 1);
    assert.equal(byTag(svgs[0], "path").length, 1);
    const prereq = byClass(map, "workflow-prerequisites")[0];
    assert.equal(prereq.textContent, "Needs: Quoted step, missing_dep");
  } finally {
    globalThis.document = prevDoc;
    globalThis.requestAnimationFrame = prevRaf;
  }
});
