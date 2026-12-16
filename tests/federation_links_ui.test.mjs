import assert from "node:assert/strict";
import test from "node:test";

import {
  buildExternalPeerCardModel,
  buildFederationCardModel,
  decideExternalPeer,
  decideFederationPairing,
  formatMatchingCode,
} from "../assistant_gateway/onboarding_web/assets/federation_links.mjs";

test("formatMatchingCode splits 8-char code for out-of-band reading", () => {
  assert.equal(formatMatchingCode("m4n8p2qx"), "M4N8-P2QX");
});

test("buildFederationCardModel keeps TeamLead recommendation strictly advisory", () => {
  const card = buildFederationCardModel({
    pairing_id: "fpair_1",
    peer: "inst_beta",
    peer_endpoint: "tls://beta.example:7422",
    matching_code: "M4N8P2QX",
    state: "pending",
    scope: { teams: ["team_a"], peer_teams: ["team_b"], kinds: ["task.request"], quotas: { messages_per_hour: 100 } },
    recommendation: {
      suggested_decision: "narrow",
      summary: "Keep quota at 100/hr",
      notes: "Checked partner team scope.",
    },
  });
  assert.equal(card.matchingCode, "M4N8-P2QX");
  assert.equal(card.approvalEnabled, false);
  assert.match(card.inactiveNotice, /not yet active/i);
  assert.equal(card.recommendation.label, "TeamLead recommendation (advisory only)");
  assert.equal(card.recommendation.suggestedDecision, "narrow");

  const activeCard = buildFederationCardModel(
    { pairing_id: "fpair_2", peer: "inst_gamma", matching_code: "M4N8P2QX", state: "pending" },
    { federationActive: true }
  );
  assert.equal(activeCard.approvalEnabled, true);
  assert.equal(activeCard.inactiveNotice, null);
});

test("buildExternalPeerCardModel and decide helpers post exact payloads", async () => {
  const card = buildExternalPeerCardModel({
    peer_id: "ext_a2a_1",
    adapter_id: "a2a-partner-1",
    protocol: "a2a",
    display_name: "Partner Team",
    agent_card_url: "https://partner.example/.well-known/agent-card.json",
    agent_card_sha256: "abc123",
    direction: "bidirectional",
    matching_code: "R6T9W3YB",
    state: "pending",
    teams: ["team_a"],
    standing_tools: ["fn:web_research"],
  });
  assert.equal(card.protocol, "A2A");
  assert.equal(card.matchingCode, "R6T9-W3YB");
  assert.equal(card.approvalEnabled, false);
  assert.match(card.inactiveNotice, /not yet active/i);

  const calls = [];
  const fakeFetch = async (url, init) => {
    calls.push({ url, body: JSON.parse(init.body) });
    return { json: async () => ({ outcome: "ok" }) };
  };
  await decideFederationPairing(fakeFetch, "fpair_1", { decision: "approve", note: "Matched" });
  await decideExternalPeer(fakeFetch, "ext_a2a_1", { decision: "deny", note: "Mismatch" });
  assert.equal(calls.length, 2);
  assert.equal(calls[0].url, "/api/web-chat/federation/pairings/fpair_1/decision");
  assert.equal(calls[1].url, "/api/web-chat/external-peers/ext_a2a_1/decision");
});
