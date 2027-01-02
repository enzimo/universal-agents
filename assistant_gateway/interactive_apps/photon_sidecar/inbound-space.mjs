// The chat ("space") an inbound Photon message came from, as the Python app
// reads it (assistant_gateway/interactive_apps/photon.py).
//
// iMessage spaces carry `type` ("dm" | "group") and `phone` directly. A type
// the provider did not report stays null rather than a guess: the Python app
// treats only "dm" as a private chat (commands such as /upgrade, whose reply
// holds a private link, run only there), and keeps its own rule for which
// group allowlist applies.
function nonEmptyString(value) {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

export function normalizeSpace(space, messageSpace) {
  const fromSpace = space && typeof space === "object" ? space : {};
  const fromMessage = messageSpace && typeof messageSpace === "object" ? messageSpace : {};
  return {
    id: nonEmptyString(fromSpace.id) ?? nonEmptyString(fromMessage.id) ?? null,
    type: nonEmptyString(fromSpace.type) ?? nonEmptyString(fromMessage.type) ?? null,
    phone: nonEmptyString(fromSpace.phone) ?? nonEmptyString(fromMessage.phone) ?? null,
  };
}
