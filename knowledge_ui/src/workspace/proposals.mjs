/**
 * Shared plain-language refusal formatting and proposal decision helpers for
 * `/knowledge`, reusing the canonical copy from `knowledge_page.mjs` (C73).
 */

import {
  BULK_REFUSAL_TEXT,
  REFUSAL_TEXT,
  TEXT,
  bulkConfirmLabel,
  bulkResultText,
  mergedText,
} from "../../../assistant_gateway/onboarding_web/assets/knowledge_page.mjs";
import { formatFailureMessage } from "../api/session.mjs";

export {
  BULK_REFUSAL_TEXT,
  REFUSAL_TEXT,
  TEXT,
  bulkConfirmLabel,
  bulkResultText,
  mergedText,
};

/**
 * Translates structured gateway refusal codes into plain-language person-facing
 * messages before falling back to the server message (C73.4).
 */
export function formatRefusalMessage(error, fallbackMessage) {
  const code = String(error?.code || "").trim();
  const mergedInto = error?.payload?.merged_into || error?.payload?.target_page;
  if (code === "merged" && mergedInto) {
    return mergedText(mergedInto);
  }
  if (code === "review_required") {
    return TEXT.REVIEW;
  }
  if (code && REFUSAL_TEXT[code]) {
    return REFUSAL_TEXT[code];
  }
  return formatFailureMessage(error, fallbackMessage);
}

/**
 * Returns true when the target page's current revision differs from the
 * proposal's `base_revision`.
 */
export function isProposalStale(proposal) {
  if (!proposal || !proposal.current) return false;
  return Number(proposal.current.revision) !== Number(proposal.base_revision);
}

/**
 * Computes human-readable title, summary, and tag changes between a current
 * page and a proposed edit (C73.3).
 */
export function computeProposalFieldChanges(current, proposal) {
  if (!current || !proposal) return [];
  const normText = value => (value === undefined || value === null ? "" : String(value).trim());
  const normTags = value => (Array.isArray(value) ? value.map(t => normText(t)).filter(Boolean).join(", ") : "");
  const candidates = [
    { label: "Title", before: normText(current.title), after: normText(proposal.title) },
    { label: "Topic", before: normText(current.topic_path), after: normText(proposal.topic_path) },
    { label: "Summary", before: normText(current.summary), after: normText(proposal.summary) },
    { label: "Tags", before: normTags(current.tags), after: normTags(proposal.tags) },
  ];
  return candidates.filter(entry => entry.before !== entry.after);
}

/**
 * Runs a bulk publish or withdraw across `items`, continuing after individual
 * refusals (like stale conflicts or flagged content) and reporting every
 * remaining proposal with plain reasons (C73.1). Stops immediately on session
 * expiry (401) or cross-person account change (`person_changed`).
 */
export async function executeBulkProposalDecision({
  decision,
  items,
  apiClient,
  onProgress = null,
}) {
  const safeDecision = decision === "withdraw" ? "withdraw" : "publish";
  const fallback =
    safeDecision === "publish"
      ? "The proposal was not published."
      : "The proposal was not withdrawn.";
  const results = [];
  let stoppedEarlyError = null;

  for (let index = 0; index < items.length; index += 1) {
    const item = items[index];
    onProgress?.(index + 1, items.length);
    const title = String(item?.title || item?.page || item?.contribution_id || "Proposal").trim();
    try {
      if (safeDecision === "withdraw") {
        await apiClient.withdrawContribution(item.contribution_id, {});
      } else {
        // Send an empty payload matching `knowledge_page.mjs`: the team services
        // compare against the proposal's own base_revision and hold flagged items
        // back with `review_required` so the person opens and reviews them.
        await apiClient.publishContribution(item.contribution_id, {});
      }
      results.push({ ok: true, id: item.contribution_id, title });
    } catch (err) {
      const code = String(err?.code || "").trim();
      if (code === "person_changed" || err?.status === 401) {
        stoppedEarlyError = err;
        break;
      }
      const reason = BULK_REFUSAL_TEXT[code] || formatRefusalMessage(err, fallback);
      results.push({ ok: false, id: item.contribution_id, title, reason, code });
    }
  }

  const { heading, failures } = bulkResultText(safeDecision, results);
  return {
    decision: safeDecision,
    results,
    heading,
    failures,
    succeededIds: results.filter(r => r.ok).map(r => r.id),
    stoppedEarlyError,
  };
}
