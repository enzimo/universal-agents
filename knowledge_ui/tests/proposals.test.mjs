import assert from "node:assert/strict";
import test from "node:test";

import {
  TEXT,
  computeProposalFieldChanges,
  executeBulkProposalDecision,
  formatRefusalMessage,
  isProposalStale,
} from "../src/workspace/proposals.mjs";

test("formatRefusalMessage maps server refusal codes to plain-language person copy (C73.4)", () => {
  const conflictErr = Object.assign(
    new Error("team/ops changed since you read it: it is at revision 5, not 4."),
    { code: "conflict", status: 409 },
  );
  assert.equal(formatRefusalMessage(conflictErr, "Fallback"), TEXT.CONFLICT);

  const existsErr = Object.assign(new Error("Slug already exists."), {
    code: "page_exists",
    status: 409,
  });
  assert.equal(formatRefusalMessage(existsErr, "Fallback"), TEXT.PAGE_EXISTS);

  const notFoundErr = Object.assign(new Error("Missing."), {
    code: "not_found",
    status: 404,
  });
  assert.equal(formatRefusalMessage(notFoundErr, "Fallback"), TEXT.NOT_FOUND);

  const sensitiveErr = Object.assign(new Error("Blocked secret."), {
    code: "sensitive_content",
    status: 422,
  });
  assert.equal(formatRefusalMessage(sensitiveErr, "Fallback"), TEXT.SENSITIVE);

  const reviewErr = Object.assign(new Error("Needs confirm_review."), {
    code: "review_required",
    status: 409,
  });
  assert.equal(formatRefusalMessage(reviewErr, "Fallback"), TEXT.REVIEW);

  const mergedErr = Object.assign(new Error("Merged."), {
    code: "merged",
    status: 409,
    payload: { merged_into: "team/release-guide" },
  });
  assert.match(formatRefusalMessage(mergedErr, "Fallback"), /leads to release-guide/);

  const mergedLegacyErr = Object.assign(new Error("Merged."), {
    code: "merged",
    status: 409,
    payload: { target_page: "team/release-guide" },
  });
  assert.match(formatRefusalMessage(mergedLegacyErr, "Fallback"), /leads to release-guide/);
});

test("computeProposalFieldChanges and isProposalStale surface metadata diffs and stale revisions (C73.3)", () => {
  const current = {
    title: "Release Guide",
    topic_path: "team/ops/releases",
    summary: "Old summary",
    tags: ["ops", "release"],
    revision: 5,
  };
  const proposal = {
    title: "Release Checklist",
    topic_path: "team/engineering/releases",
    summary: "Old summary",
    tags: ["ops", "release", "2026"],
    base_revision: 4,
    current,
  };

  assert.equal(isProposalStale(proposal), true);
  assert.equal(isProposalStale({ ...proposal, base_revision: 5 }), false);

  const changes = computeProposalFieldChanges(current, proposal);
  assert.deepEqual(changes, [
    { label: "Title", before: "Release Guide", after: "Release Checklist" },
    { label: "Topic", before: "team/ops/releases", after: "team/engineering/releases" },
    { label: "Tags", before: "ops, release", after: "ops, release, 2026" },
  ]);
});

test("executeBulkProposalDecision continues past a middle refusal and reports published count + remaining items (C73.1)", async () => {
  const called = [];
  const apiClient = {
    async publishContribution(id, payload) {
      called.push({ id, payload });
      if (id === "c2") {
        const err = new Error("Revision mismatch");
        err.code = "conflict";
        err.status = 409;
        throw err;
      }
      if (id === "c3") {
        const err = new Error("Flagged");
        err.code = "review_required";
        err.status = 409;
        throw err;
      }
      return { status: "ok" };
    },
    async withdrawContribution(id) {
      called.push({ id, withdraw: true });
      return { status: "ok" };
    },
  };

  const progress = [];
  const outcome = await executeBulkProposalDecision({
    decision: "publish",
    items: [
      { contribution_id: "c1", title: "Home update" },
      { contribution_id: "c2", title: "Deploy steps" },
      { contribution_id: "c3", title: "On-call contacts" },
      { contribution_id: "c4", title: "Glossary" },
    ],
    apiClient,
    onProgress: (i, n) => progress.push([i, n]),
  });

  // All 4 proposals were attempted despite c2 and c3 refusing; empty payload sent per classic parity.
  assert.equal(called.length, 4);
  assert.deepEqual(called[0], { id: "c1", payload: {} });
  assert.deepEqual(progress, [
    [1, 4],
    [2, 4],
    [3, 4],
    [4, 4],
  ]);
  assert.equal(outcome.heading, "Published 2 of 4 proposals");
  assert.deepEqual(outcome.succeededIds, ["c1", "c4"]);
  assert.equal(outcome.failures.length, 2);
  assert.match(outcome.failures[0], /^Deploy steps: the page changed after this was proposed/);
  assert.match(outcome.failures[1], /^On-call contacts: it contains details that need your decision/);
  assert.equal(outcome.stoppedEarlyError, null);
});

test("executeBulkProposalDecision stops immediately on person_changed or 401 session expiry", async () => {
  const called = [];
  const apiClient = {
    async publishContribution(id) {
      called.push(id);
      if (id === "c2") {
        const err = new Error("Account switched");
        err.code = "person_changed";
        err.status = 403;
        throw err;
      }
      return { status: "ok" };
    },
  };

  const outcome = await executeBulkProposalDecision({
    decision: "publish",
    items: [
      { contribution_id: "c1", title: "One" },
      { contribution_id: "c2", title: "Two" },
      { contribution_id: "c3", title: "Three" },
    ],
    apiClient,
  });

  assert.deepEqual(called, ["c1", "c2"]);
  assert.equal(outcome.stoppedEarlyError?.code, "person_changed");
  assert.deepEqual(outcome.succeededIds, ["c1"]);
});
