/**
 * Administrator Inbox UI module for remote host join approvals and invites (Decision 125).
 *
 * Uses safe DOM creation (`textContent` only, zero HTML injection) to display:
 * - pending host joins with their deterministic 8-character `review_code`,
 *   `key_fingerprint_sha256`, requested teams/roles/tools/connection class,
 *   and TeamLead's read-only recommendation;
 * - Approve / Deny actions wired to `/api/web-chat/host-joins/{join_id}/decision`.
 */

export const HOST_JOINS_API = "/api/web-chat/host-joins";
export const HOST_INVITES_API = "/api/web-chat/host-invites";
export const REMOTE_HOSTS_ACTIVE = false;
export const REMOTE_HOSTS_INACTIVE_NOTICE =
  "Remote hosts (Protocol 1.1) are not yet active in this release because workers do not enforce remote access or custody checks yet. Run workers on the same machine as the team; you can still list earlier requests.";

function el(doc, tag, className, text) {
  const node = doc.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== undefined && text !== null) {
    node.textContent = String(text);
  }
  return node;
}

export function renderHostJoinCard(
  doc,
  join,
  { onDecide, remoteHostsActive = REMOTE_HOSTS_ACTIVE } = {}
) {
  const card = el(doc, "article", "access-inbox-card host-join-card");
  card.dataset.joinId = String(join.join_id || "");

  const header = el(doc, "div", "host-join-card-header");
  header.appendChild(el(doc, "strong", "host-join-runtime", join.runtime || "unknown-host"));
  header.appendChild(el(doc, "span", "access-inbox-status", join.state || "pending"));
  card.appendChild(header);

  const codeRow = el(doc, "p", "host-join-review-code");
  codeRow.appendChild(el(doc, "span", null, "Matching code: "));
  codeRow.appendChild(el(doc, "code", "host-join-code-value", join.review_code || ""));
  card.appendChild(codeRow);

  const keyRow = el(doc, "p", "host-join-key");
  keyRow.appendChild(el(doc, "span", null, "Application key: "));
  keyRow.appendChild(el(doc, "code", null, join.application_key?.key_id || ""));
  card.appendChild(keyRow);

  const scopeText = [
    `Teams: ${(join.teams || []).join(", ") || "none"}`,
    `Roles: ${(join.roles || []).join(", ") || "none"}`,
    `Connection: ${join.connection_class || "connected"}`,
    `Sessions: ${join.session_limit ?? 0}`,
    Array.isArray(join.tools) ? `Tools: ${join.tools.join(", ") || "none"}` : "Tools: main machine",
  ].join(" · ");
  card.appendChild(el(doc, "p", "host-join-scope", scopeText));

  if (join.recommendation && join.recommendation.summary) {
    const rec = el(doc, "p", "host-join-recommendation");
    const recLabel = join.recommendation.suggested_decision
      ? `Recommendation (${join.recommendation.suggested_decision}, ${join.recommendation.recommended_by_runtime || "TeamLead"}): `
      : `Recommendation (${join.recommendation.recommended_by_runtime || "TeamLead"}): `;
    rec.appendChild(el(doc, "strong", null, recLabel));
    rec.appendChild(el(doc, "span", null, join.recommendation.summary));
    card.appendChild(rec);
  }

  if (join.state === "pending" && !remoteHostsActive) {
    card.appendChild(
      el(doc, "p", "host-join-inactive-notice", REMOTE_HOSTS_INACTIVE_NOTICE)
    );
  }

  if (join.state === "pending" && typeof onDecide === "function") {
    const actions = el(doc, "div", "host-join-actions");
    if (remoteHostsActive) {
      const approveBtn = el(doc, "button", "btn btn-primary", "Approve host");
      approveBtn.type = "button";
      approveBtn.addEventListener("click", () => onDecide(join.join_id, "approve"));
      actions.appendChild(approveBtn);
    }

    const denyBtn = el(doc, "button", "btn btn-secondary", "Deny");
    denyBtn.type = "button";
    denyBtn.addEventListener("click", () => onDecide(join.join_id, "deny"));
    actions.appendChild(denyBtn);
    card.appendChild(actions);
  }

  return card;
}

export function renderHostJoinList(doc, container, joins, handlers = {}) {
  container.textContent = "";
  const items = Array.isArray(joins) ? joins : [];
  if (!items.length) {
    container.appendChild(el(doc, "p", "access-inbox-empty", "No remote host join requests."));
    return;
  }
  for (const join of items) {
    container.appendChild(renderHostJoinCard(doc, join, handlers));
  }
}
