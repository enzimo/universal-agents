/**
 * Standalone `/knowledge` browser session and gateway API client (C05).
 *
 * Startup sequence:
 * 1. `GET /api/web-chat/session` (`cache: "no-store"`, `credentials: "same-origin"`)
 *    - 401 -> `unauthenticated` (caller redirects to `/webchat?view=knowledge`)
 *    - `permanent_token_required: true` -> `enrollment_required` (redirect to `/webchat?view=knowledge`)
 *    - otherwise stores `permission_csrf_token` in closure memory only (never in storage).
 * 2. `GET /api/web-chat/knowledge/access` -> confirms Knowledge Base is enabled.
 * 3. `ensureSessionKey()` -> single-flight, generation-guarded `GET /api/web-chat/sessions`
 *    (or `POST /api/web-chat/sessions` if empty), matching `ensureRuntimeControlsSession`.
 *
 * Any subsequent HTTP 401 clears in-memory auth state and notifies `onUnauthorized`
 * without forcing navigation so the UI preserves unsaved editor drafts.
 */

export const CSRF_HEADER = "X-UA-Permission-CSRF";
export const KNOWLEDGE_API_BASE = "/api/web-chat/knowledge";
export const SIGN_IN_REDIRECT_URL = "/webchat?view=knowledge";
export const SESSION_RESTORE_TIMEOUT_MS = 5000;
export const EXPIRED_SESSION_MESSAGE = "Your sign-in session expired. Sign in again, then retry.";
export const NETWORK_FAILURE_MESSAGE =
  "The request did not reach the gateway. Check your connection and try again.";

function buildGatewayError(payload, status, fallbackMessage) {
  const body = payload && typeof payload === "object" ? payload : {};
  const errObj = body.error;
  let message = fallbackMessage;
  if (errObj && typeof errObj === "object") {
    const joined = [errObj.message, errObj.recovery].filter(Boolean).join(" ").trim();
    if (joined) message = joined;
  } else if (typeof body.message === "string" && body.message.trim()) {
    message = body.message.trim();
  } else if (typeof errObj === "string" && errObj.trim()) {
    message = errObj.trim();
  }
  const error = new Error(message || fallbackMessage);
  error.status = status;
  error.code = errObj && typeof errObj === "object" ? String(errObj.code || "") : "";
  error.payload = body;
  return error;
}

export function formatFailureMessage(error, fallbackMessage) {
  const msg = String(error?.message ?? "").trim();
  if (
    error instanceof TypeError ||
    /failed to fetch|networkerror|network request failed/i.test(msg)
  ) {
    return NETWORK_FAILURE_MESSAGE;
  }
  return msg || fallbackMessage;
}

export function parseContentDispositionFilename(headerValue, fallback = "knowledge-export.zip") {
  const raw = String(headerValue || "");
  const utf8Match = /filename\*\s*=\s*UTF-8''([^;\r\n]+)/i.exec(raw);
  if (utf8Match) {
    try {
      const decoded = decodeURIComponent(utf8Match[1].trim());
      if (decoded) return decoded;
    } catch {
      // Fall through to quoted filename parameter.
    }
  }
  const plainMatch = /filename\s*=\s*"([^"\r\n]+)"/i.exec(raw) || /filename\s*=\s*([^;\r\n]+)/i.exec(raw);
  if (plainMatch && plainMatch[1].trim()) {
    return plainMatch[1].trim();
  }
  return fallback;
}

function encodePagePath(space, slug, suffix = "") {
  return `${KNOWLEDGE_API_BASE}/pages/${encodeURIComponent(String(space))}/${encodeURIComponent(String(slug))}${suffix}`;
}

export function createKnowledgeApiClient({
  fetchImpl = globalThis.fetch?.bind(globalThis),
  onUnauthorized = null,
  restoreTimeoutMs = SESSION_RESTORE_TIMEOUT_MS,
} = {}) {
  if (typeof fetchImpl !== "function") {
    throw new Error("A fetch implementation is required.");
  }

  let generation = 0;
  let csrfToken = "";
  let sessionKey = "";
  let sessionInfo = null;
  let sessionKeyLookup = null;

  function assertGeneration(expectedGen) {
    if (expectedGen !== generation) {
      throw new DOMException("The session ended.", "AbortError");
    }
  }

  function clearAuthState() {
    generation += 1;
    csrfToken = "";
    sessionKey = "";
    sessionInfo = null;
    sessionKeyLookup = null;
  }

  function handleUnauthorized(requestedGen, response) {
    if (requestedGen !== generation) return;
    clearAuthState();
    if (typeof onUnauthorized === "function") {
      onUnauthorized({
        status: response?.status ?? 401,
        redirectUrl: SIGN_IN_REDIRECT_URL,
      });
    }
  }

  async function parseJsonResponse(response, fallbackMessage, requestedGen) {
    let payload = {};
    if (typeof response.text === "function") {
      try {
        const rawText = await response.text();
        const trimmed = String(rawText || "").trim();
        if (trimmed) {
          try {
            payload = JSON.parse(trimmed);
          } catch {
            payload = { message: trimmed };
          }
        }
      } catch {
        payload = {};
      }
    } else if (typeof response.json === "function") {
      try {
        payload = await response.json();
      } catch {
        payload = {};
      }
    }
    assertGeneration(requestedGen);
    if (response.ok) return payload;
    if (response.status === 401) {
      handleUnauthorized(requestedGen, response);
    }
    const err = buildGatewayError(payload, response.status, fallbackMessage);
    const retryAfter = response.headers?.get?.("Retry-After");
    if (retryAfter) err.retryAfter = retryAfter;
    throw err;
  }

  async function fetchWithTimeout(url, options, timeoutMs) {
    const controller = new AbortController();
    const timer = setTimeout(() => {
      controller.abort(new DOMException("Session restoration timed out.", "TimeoutError"));
    }, timeoutMs);
    try {
      return await fetchImpl(url, { ...options, signal: controller.signal });
    } finally {
      clearTimeout(timer);
    }
  }

  async function ensureSessionKey(expectedGen = generation) {
    assertGeneration(expectedGen);
    if (sessionKey) return sessionKey;
    if (sessionKeyLookup && sessionKeyLookup.generation === expectedGen) {
      return sessionKeyLookup.promise;
    }

    const lookup = { generation: expectedGen, promise: null };
    lookup.promise = (async () => {
      const listResp = await fetchImpl("/api/web-chat/sessions", {
        cache: "no-store",
        credentials: "same-origin",
      });
      assertGeneration(expectedGen);
      const listPayload = await parseJsonResponse(
        listResp,
        "Unable to load Web Chat sessions.",
        expectedGen,
      );
      const sessions = Array.isArray(listPayload.sessions) ? listPayload.sessions : [];
      const firstKey = sessions.length > 0 ? String(sessions[0]?.session_key || "").trim() : "";
      if (firstKey) {
        sessionKey = firstKey;
        return sessionKey;
      }

      const createResp = await fetchImpl("/api/web-chat/sessions", {
        method: "POST",
        credentials: "same-origin",
      });
      assertGeneration(expectedGen);
      const createdPayload = await parseJsonResponse(
        createResp,
        "Unable to create a Web Chat session.",
        expectedGen,
      );
      const createdKey = String(createdPayload?.session?.session_key || "").trim();
      if (!createdKey) {
        throw new Error("The gateway did not return a Web Chat session key.");
      }
      sessionKey = createdKey;
      return sessionKey;
    })().finally(() => {
      if (sessionKeyLookup === lookup) {
        sessionKeyLookup = null;
      }
    });

    sessionKeyLookup = lookup;
    return lookup.promise;
  }

  async function bootstrap() {
    clearAuthState();
    const activeGen = generation;

    const sessionResp = await fetchWithTimeout(
      "/api/web-chat/session",
      { cache: "no-store", credentials: "same-origin" },
      restoreTimeoutMs,
    );
    assertGeneration(activeGen);

    if (sessionResp.status === 401) {
      return { status: "unauthenticated", redirectUrl: SIGN_IN_REDIRECT_URL };
    }

    const payload = await parseJsonResponse(
      sessionResp,
      "Unable to restore your sign-in session.",
      activeGen,
    );
    if (payload.permanent_token_required) {
      return {
        status: "enrollment_required",
        redirectUrl: SIGN_IN_REDIRECT_URL,
        session: payload,
      };
    }

    csrfToken = String(payload.permission_csrf_token || "");
    sessionInfo = {
      assistantName: String(payload.assistant_name || "Universal Agents"),
      displayName: String(payload.display_name || payload.canonical_user_id || ""),
      principalKind: String(payload.principal_kind || ""),
    };

    const accessResp = await fetchImpl(`${KNOWLEDGE_API_BASE}/access`, {
      cache: "no-store",
      credentials: "same-origin",
    });
    assertGeneration(activeGen);
    if (accessResp.status === 401) {
      clearAuthState();
      return { status: "unauthenticated", redirectUrl: SIGN_IN_REDIRECT_URL };
    }
    const accessPayload = await parseJsonResponse(
      accessResp,
      "Could not check whether the Knowledge Base is enabled.",
      activeGen,
    );
    if (accessPayload.enabled !== true) {
      return { status: "knowledge_disabled", session: sessionInfo };
    }

    const resolvedKey = await ensureSessionKey(activeGen);
    return { status: "ready", session: sessionInfo, sessionKey: resolvedKey };
  }

  async function getJson(path, params = {}, fallbackMessage = "Request failed.") {
    const activeGen = generation;
    const key = await ensureSessionKey(activeGen);
    assertGeneration(activeGen);
    const qs = new URLSearchParams({ session_key: key });
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== null && v !== "") {
        qs.set(k, String(v));
      }
    }
    const response = await fetchImpl(`${path}?${qs.toString()}`, {
      cache: "no-store",
      credentials: "same-origin",
    });
    assertGeneration(activeGen);
    return parseJsonResponse(response, fallbackMessage, activeGen);
  }

  async function postJson(path, body = {}, fallbackMessage = "Save failed.") {
    const activeGen = generation;
    if (!csrfToken) {
      const err = new Error(EXPIRED_SESSION_MESSAGE);
      err.status = 401;
      err.code = "session_expired";
      throw err;
    }
    const key = await ensureSessionKey(activeGen);
    assertGeneration(activeGen);
    const response = await fetchImpl(path, {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        [CSRF_HEADER]: csrfToken,
      },
      body: JSON.stringify({ ...body, session_key: key }),
    });
    assertGeneration(activeGen);
    return parseJsonResponse(response, fallbackMessage, activeGen);
  }

  async function downloadExport({
    format = "markdown",
    space = "team",
    includeArchived = false,
    includeNotes = true,
  } = {}) {
    const activeGen = generation;
    const key = await ensureSessionKey(activeGen);
    assertGeneration(activeGen);
    const qs = new URLSearchParams({
      session_key: key,
      format: String(format),
      space: String(space),
      include_archived: includeArchived ? "true" : "false",
      include_notes: includeNotes ? "true" : "false",
    });
    const response = await fetchImpl(`${KNOWLEDGE_API_BASE}/export?${qs.toString()}`, {
      cache: "no-store",
      credentials: "same-origin",
    });
    assertGeneration(activeGen);
    if (!response.ok) {
      await parseJsonResponse(response, "Could not build the Knowledge Base export.", activeGen);
    }
    const blob = await response.blob();
    assertGeneration(activeGen);
    const hdr = name => response.headers?.get?.(name) ?? "";
    return {
      blob,
      filename: parseContentDispositionFilename(hdr("Content-Disposition")),
      scope: hdr("X-Knowledge-Export-Scope") || String(space),
      format: hdr("X-Knowledge-Export-Format") || String(format),
      pageCount: Number.parseInt(hdr("X-Knowledge-Export-Page-Count") || "0", 10) || 0,
      truncated: hdr("X-Knowledge-Export-Truncated").toLowerCase() === "true",
      incomplete: hdr("X-Knowledge-Export-Incomplete").toLowerCase() === "true",
      pageLimit: Number.parseInt(hdr("X-Knowledge-Export-Page-Limit") || "0", 10) || 0,
      totalAvailable: Number.parseInt(hdr("X-Knowledge-Export-Total-Available") || "0", 10) || 0,
      failedReads: Number.parseInt(hdr("X-Knowledge-Export-Failed-Reads") || "0", 10) || 0,
    };
  }

  return {
    bootstrap,
    ensureSessionKey,
    reset: clearAuthState,
    getSessionInfo: () => sessionInfo,
    getSessionKey: () => sessionKey,
    hasCsrfToken: () => Boolean(csrfToken),

    listPages: ({ space = "team", status = "active", query = "", offset = 0 } = {}) =>
      getJson(
        `${KNOWLEDGE_API_BASE}/pages`,
        { space, status, query, offset },
        "Could not load the page list.",
      ),
    readPage: (space, slug, { revision } = {}) =>
      getJson(
        encodePagePath(space, slug),
        revision ? { revision } : {},
        "Could not load this page.",
      ),
    pageHistory: (space, slug) =>
      getJson(encodePagePath(space, slug, "/history"), {}, "Could not load page history."),
    createPage: (space, payload) =>
      postJson(
        `${KNOWLEDGE_API_BASE}/pages/${encodeURIComponent(String(space))}`,
        payload,
        "The page was not created.",
      ),
    savePage: (space, slug, payload) =>
      postJson(encodePagePath(space, slug, "/save"), payload, "The page was not saved."),
    addNote: (space, slug, { note, confirm_review = false }) =>
      postJson(
        encodePagePath(space, slug, "/notes"),
        { note, confirm_review },
        "The note was not added.",
      ),
    archivePage: (space, slug, { base_revision }) =>
      postJson(
        encodePagePath(space, slug, "/archive"),
        { base_revision },
        "The page was not archived.",
      ),
    revertPage: (space, slug, { revision, base_revision }) =>
      postJson(
        encodePagePath(space, slug, "/revert"),
        { revision, base_revision },
        "The page was not reverted.",
      ),
    counts: () =>
      getJson(`${KNOWLEDGE_API_BASE}/counts`, {}, "Could not read waiting proposal counts."),
    getAdvanceApproval: () =>
      getJson(
        `${KNOWLEDGE_API_BASE}/advance-approval`,
        {},
        "Could not read the Publishing without asking setting.",
      ),
    setAdvanceApproval: on =>
      postJson(
        `${KNOWLEDGE_API_BASE}/advance-approval`,
        { on: Boolean(on) },
        "The setting was not changed.",
      ),
    listContributions: ({ offset = 0 } = {}) =>
      getJson(
        `${KNOWLEDGE_API_BASE}/contributions`,
        { offset },
        "Could not load waiting proposals.",
      ),
    readContribution: id =>
      getJson(
        `${KNOWLEDGE_API_BASE}/contributions/${encodeURIComponent(String(id))}`,
        {},
        "Could not load this proposal.",
      ),
    publishContribution: (id, payload = {}) =>
      postJson(
        `${KNOWLEDGE_API_BASE}/contributions/${encodeURIComponent(String(id))}/publish`,
        payload,
        "The proposal was not published.",
      ),
    withdrawContribution: (id, payload = {}) =>
      postJson(
        `${KNOWLEDGE_API_BASE}/contributions/${encodeURIComponent(String(id))}/withdraw`,
        payload,
        "The proposal was not withdrawn.",
      ),
    health: ({ space = "team", refresh = false } = {}) =>
      getJson(
        `${KNOWLEDGE_API_BASE}/health`,
        { space, refresh: refresh ? "true" : "false" },
        "Could not load Wiki Health.",
      ),
    downloadExport,
  };
}
