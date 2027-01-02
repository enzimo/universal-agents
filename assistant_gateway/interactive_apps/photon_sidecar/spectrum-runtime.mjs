const NODE_VERSION_RE = /^(\d+)\.(\d+)(?:\.(\d+))?(?:[-+].*)?$/;

export function isSupportedNodeVersion(version = process.versions.node) {
  const match = NODE_VERSION_RE.exec(String(version ?? "").trim());
  if (!match) return false;
  const major = Number(match[1]);
  const minor = Number(match[2]);
  return major > 24 || (major === 24 && minor >= 5);
}
