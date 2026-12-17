/**
 * Gateway Inbox UI module for Federation Pairings, Team Links, and External (A2A/ACP) Peers.
 *
 * Security & UI invariants:
 * - Matching verification codes are always rendered verbatim and never editable.
 * - TeamLead recommendations are clearly attributed as advisory text only and never
 *   override peer endpoints, authority keys, Agent Card digests, or approval buttons.
 * - All DOM rendering uses textContent (no innerHTML interpolation).
 */

export const FEDERATION_API = "/api/web-chat/federation";
export const TEAM_LINKS_API = "/api/web-chat/team-links";
export const EXTERNAL_PEERS_API = "/api/web-chat/external-peers";
export const FEDERATION_ACTIVE = false;
export const FEDERATION_INACTIVE_NOTICE =
  "Cross-installation federation and external peer pairing (Protocol 1.2) are not yet active in this release because runtime quota checks and external adapters are not enabled yet. Keep work within this installation (same-installation team links remain available); you can still list earlier requests.";

export function formatMatchingCode(code) {
  const clean = String(code || "").trim().toUpperCase();
  if (clean.length === 8) {
    return `${clean.slice(0, 4)}-${clean.slice(4)}`;
  }
  return clean || "UNKNOWN";
}

export function buildFederationCardModel(
  pairing,
  { federationActive = FEDERATION_ACTIVE } = {}
) {
  const rec = pairing && pairing.recommendation ? pairing.recommendation : null;
  const scope = pairing.approved_scope || pairing.scope || {};
  return {
    pairingId: String(pairing.pairing_id || ""),
    peer: String(pairing.peer || ""),
    endpoint: String(pairing.peer_endpoint || ""),
    matchingCode: formatMatchingCode(pairing.matching_code),
    state: String(pairing.state || "pending"),
    approvalEnabled: Boolean(federationActive),
    inactiveNotice: federationActive ? null : FEDERATION_INACTIVE_NOTICE,
    teams: Array.isArray(scope.teams) ? [...scope.teams] : [],
    peerTeams: Array.isArray(scope.peer_teams) ? [...scope.peer_teams] : [],
    kinds: Array.isArray(scope.kinds) ? [...scope.kinds] : [],
    quotas: scope.quotas || null,
    recommendation: rec
      ? {
          label: "TeamLead recommendation (advisory only)",
          suggestedDecision: String(rec.suggested_decision || ""),
          summary: String(rec.summary || ""),
          notes: String(rec.notes || ""),
        }
      : null,
  };
}

export function buildExternalPeerCardModel(
  peer,
  { federationActive = FEDERATION_ACTIVE } = {}
) {
  const rec = peer && peer.recommendation ? peer.recommendation : null;
  return {
    peerId: String(peer.peer_id || ""),
    adapterId: String(peer.adapter_id || ""),
    protocol: String(peer.protocol || "a2a").toUpperCase(),
    displayName: String(peer.display_name || ""),
    agentCardUrl: String(peer.agent_card_url || ""),
    agentCardSha256: String(peer.agent_card_sha256 || ""),
    direction: String(peer.direction || "bidirectional"),
    matchingCode: formatMatchingCode(peer.matching_code),
    state: String(peer.state || "pending"),
    approvalEnabled: Boolean(federationActive),
    inactiveNotice: federationActive ? null : FEDERATION_INACTIVE_NOTICE,
    teams: Array.isArray(peer.teams) ? [...peer.teams] : [],
    standingTools: Array.isArray(peer.standing_tools) ? [...peer.standing_tools] : [],
    recommendation: rec
      ? {
          label: "TeamLead recommendation (advisory only)",
          suggestedDecision: String(rec.suggested_decision || ""),
          summary: String(rec.summary || ""),
          notes: String(rec.notes || ""),
        }
      : null,
  };
}

export async function decideFederationPairing(fetchImpl, pairingId, { decision, approvedScope, note }) {
  const body = { decision };
  if (approvedScope) body.approved_scope = approvedScope;
  if (note) body.note = note;
  const res = await fetchImpl(`${FEDERATION_API}/pairings/${encodeURIComponent(pairingId)}/decision`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return res.json();
}

export async function decideExternalPeer(fetchImpl, peerId, { decision, teams, standingTools, note }) {
  const body = { decision };
  if (teams) body.teams = teams;
  if (standingTools) body.standing_tools = standingTools;
  if (note) body.note = note;
  const res = await fetchImpl(`${EXTERNAL_PEERS_API}/${encodeURIComponent(peerId)}/decision`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return res.json();
}
