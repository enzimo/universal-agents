import { X509Certificate } from "node:crypto";
import { readFileSync, statSync } from "node:fs";
import tls from "node:tls";

const rootsFile = new URL("../../../data/security/distrusted_roots.json", import.meta.url);
const SHA256_HEX_RE = /^[0-9a-f]{64}$/;
const MAX_GRPC_ROOTS_FILE_BYTES = 16 * 1024 * 1024;

export function loadBlockedRoots(filePath = rootsFile) {
  const parsed = JSON.parse(readFileSync(filePath, "utf8"));
  if (!Array.isArray(parsed) || parsed.length === 0) {
    throw new Error("distrusted_roots.json must be a non-empty JSON array");
  }
  const blocked = new Set();
  for (const entry of parsed) {
    if (!entry || typeof entry !== "object" || typeof entry.sha256 !== "string") {
      throw new Error("distrusted_roots.json contains an entry without a valid sha256 string");
    }
    const normalized = entry.sha256.replaceAll(":", "").trim().toLowerCase();
    if (!SHA256_HEX_RE.test(normalized)) {
      throw new Error("distrusted_roots.json contains a malformed sha256 digest");
    }
    blocked.add(normalized);
  }
  return blocked;
}

const blockedRoots = loadBlockedRoots();

function isDistrusted(pem) {
  const certificate = new X509Certificate(pem);
  return blockedRoots.has(certificate.fingerprint256.replaceAll(":", "").toLowerCase());
}

export function configureTrustStore() {
  // grpc-js supplies an explicit `ca` when this override is set. Check it before
  // loading the SDK, which otherwise bypasses Node's filtered default roots.
  const grpcRoots = process.env.GRPC_DEFAULT_SSL_ROOTS_FILE_PATH;
  if (grpcRoots) {
    const info = statSync(grpcRoots);
    if (!info.isFile() || info.size > MAX_GRPC_ROOTS_FILE_BYTES) {
      throw new Error("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH must reference a regular certificate file within size limits");
    }
    const certificates = readFileSync(grpcRoots, "utf8").match(
      /-----BEGIN [^-]+-----[\s\S]*?-----END [^-]+-----/g
    );
    if (!certificates?.length || certificates.some(isDistrusted)) {
      throw new Error("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH must contain valid certificates without a distrusted root");
    }
  }
  // Include effective defaults, preserving private CAs from NODE_EXTRA_CA_CERTS
  // and any enabled system store. Run before any TLS connections are created.
  const roots = tls.getCACertificates("default");
  const extra = tls.getCACertificates("extra");
  // In --use-openssl-ca mode Node omits lazy OpenSSL roots from this API,
  // exposing only extras. Custom builds can add another unenumerated store.
  // Refuse these modes rather than silently dropping or broadening trust.
  const opaqueDefaults = roots.length === extra.length &&
    roots.every((pem, index) => pem === extra[index]);
  const defines = process.config?.target_defaults?.defines;
  const customOpenSSLStore = !Array.isArray(defines) || defines.some(
    (definition) => typeof definition === "string" && (
      definition.split("=", 1)[0] === "NODE_OPENSSL_CERT_STORE" ||
      (definition.startsWith("NODE_OPENSSL_SYSTEM_CERT_PATH=") &&
        !definition.endsWith('=""'))
    )
  );
  if (opaqueDefaults || customOpenSSLStore) {
    throw new Error("Cannot enumerate OpenSSL CA defaults safely; use an official Node build in bundled or system CA mode, with NODE_EXTRA_CA_CERTS for private roots");
  }
  const retained = roots.filter((pem) => !isDistrusted(pem));
  if (retained.length === 0) {
    throw new Error("No trusted CA roots remained after filtering distrusted roots");
  }
  tls.setDefaultCACertificates(retained);
  return roots.length - retained.length;
}
