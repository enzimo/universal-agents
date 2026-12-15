/**
 * Standalone `/knowledge` browser session and gateway API client (C05, C69, C70).
 *
 * Reuses `CSRF_HEADER`, `EXPIRED_SESSION_MESSAGE`, `NETWORK_FAILURE_MESSAGE`,
 * `parseResponse`, and `failureMessage` from `settings_support.mjs`.
 *
 * Startup sequence:
 * 1. `GET /api/web-chat/session` (`cache: "no-store"`, `credentials: "same-origin"`)
 *    - 401 -> `unauthenticated`
 *    - `permanent_token_required: true` -> `enrollment_required`
 *    - `user_bound: false` -> `not_registered`
 *    - otherwise stores `permission_csrf_token` in closure memory only and binds `personId`.
 * 2. `GET /api/web-chat/knowledge/access` -> confirms Knowledge Base is enabled.
 * 3. `ensureSessionKey()` -> single-flight, generation-guarded `GET /api/web-chat/sessions`
 *    (or `POST /api/web-chat/sessions` if empty).
 *
 * Cross-tab session change recovery (C69):
 * - Single-flight `refreshSession()` re-reads `/api/web-chat/session` when a write
 *   lacks a CSRF token or receives a plain-text 403, or when a read receives a
 *   plain-text 404 ("Thread not found.").
 * - Same `personId`: refreshes the in-memory CSRF token (and thread key if needed)
 *   and retries once so unsaved drafts save without reloading the page.
 * - Different `personId`: clears auth state, never retries, and calls `onUnauthorized`
 *   with `reason: "person_changed"` so the UI removes the earlier person's draft.
 * - Deduplicates `onUnauthorized` to once per ended session.
 */

import {
  CSRF_HEADER,
  EXPIRED_SESSION_MESSAGE,
  NETWORK_FAILURE_MESSAGE,
  failureMessage,
  parseResponse,
} from "../../../assistant_gateway/onboarding_web/assets/settings_support.mjs";

export {
  CSRF_HEADER,
  EXPIRED_SESSION_MESSAGE,
  NETWORK_FAILURE_MESSAGE,
  failureMessage as formatFailureMessage,
};

export const KNOWLEDGE_API_BASE = "/api/web-chat/knowledge";
export const SIGN_IN_REDIRECT_URL = "/webchat?view=knowledge";
export const SESSION_RESTORE_TIMEOUT_MS = 5000;
export const PERSON_CHANGED_MESSAGE =
  "A different person is now signed in in another tab. Reload to switch accounts.";
export const NOT_REGISTERED_MESSAGE =
  "Sign in with a registered account to use the Knowledge Base.";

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
  const plainMatch =
    /filename\s*=\s*"([^"\r\n]+)"/i.exec(raw) || /filename\s*=\s*([^;\r\n]+)/i.exec(raw);
  if (plainMatch && plainMatch[1].trim()) {
    return plainMatch[1].trim();
  }
  return fallback;
}

function encodePagePath(space, slug, suffix = "") {
  return `${KNOWLEDGE_API_BASE}/pages/${encodeURIComponent(String(space))}/${encodeURIComponent(String(slug))}${suffix}`;
}

function buildSessionError(message, status, code) {
  const err = new Error(message);
  err.status = status;
  err.code = code;
  err.payload = {};
  return err;
}

function buildSessionInfo(payload) {
  const personId = String(payload?.canonical_user_id || "").trim();
  return {
    assistantName: String(payload?.assistant_name || "Universal Agents"),
    displayName: String(payload?.display_name || personId || ""),
    personId,
    principalKind: String(payload?.principal_kind || ""),
  };
}

export function createKnowledgeApiClient({
  fetchImpl = globalThis.fetch?.bind(globalThis),
  onUnauthorized = null,
  onSessionRestored = null,
  restoreTimeoutMs = SESSION_RESTORE_TIMEOUT_MS,
} = {}) {
  if (typeof fetchImpl !== "function") {
    throw new Error("A fetch implementation is required.");
  }

  let generation = 0;
  let csrfToken = "";
  let sessionKey = "";
  let sessionInfo = null;
  let boundPersonId = "";
  let personChangedLocked = false;
  let lastUnauthorizedReason = "";
  let sessionKeyLookup = null;
  let sessionRefresh = null;

  function assertGeneration(expectedGen) {
    if (expectedGen !== generation) {
      throw new DOMException("The session ended.", "AbortError");
    }
  }

  function assertNotPersonChanged() {
    if (personChangedLocked) {
      throw buildSessionError(PERSON_CHANGED_MESSAGE, 403, "person_changed");
    }
  }

  function clearAuthState({ keepBoundPerson = false, lockPersonChanged = false } = {}) {
    generation += 1;
    csrfToken = "";
    sessionKey = "";
    sessionInfo = null;
    sessionKeyLookup = null;
    sessionRefresh = null;
    if (lockPersonChanged) {
      personChangedLocked = true;
    } else if (!keepBoundPerson) {
      boundPersonId = "";
      personChangedLocked = false;
      lastUnauthorizedReason = "";
    }
  }

  function notifySessionRestored() {
    if (lastUnauthorizedReason && lastUnauthorizedReason !== "person_changed") {
      lastUnauthorizedReason = "";
      if (typeof onSessionRestored === "function") {
        onSessionRestored();
      }
    }
  }

  function notifyUnauthorized(status, reason) {
    if (lastUnauthorizedReason === reason) return;
    if (lastUnauthorizedReason === "person_changed" && reason !== "person_changed") return;
    lastUnauthorizedReason = reason;
    if (typeof onUnauthorized === "function") {
      onUnauthorized({
        status,
        reason,
        redirectUrl: SIGN_IN_REDIRECT_URL,
      });
    }
  }

  function handleUnauthorizedResponse(requestedGen, response) {
    if (requestedGen !== generation) return;
    clearAuthState({ keepBoundPerson: true });
    notifyUnauthorized(response?.status ?? 401, "session_expired");
  }

  async function parseGatewayResponse(response, fallbackMessage, requestedGen) {
    try {
      const payload = await parseResponse(response, fallbackMessage);
      assertGeneration(requestedGen);
      return payload;
    } catch (err) {
      assertGeneration(requestedGen);
      if (err?.status === 401) {
        handleUnauthorizedResponse(requestedGen, response);
      }
      throw err;
    }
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

  async function refreshSession() {
    if (personChangedLocked) {
      return {
        ok: false,
        reason: "person_changed",
        status: 403,
        message: PERSON_CHANGED_MESSAGE,
      };
    }
    const activeGen = generation;
    if (sessionRefresh && sessionRefresh.generation === activeGen) {
      return sessionRefresh.promise;
    }

    const entry = { generation: activeGen, promise: null };
    entry.promise = (async () => {
      const resp = await fetchImpl("/api/web-chat/session", {
        cache: "no-store",
        credentials: "same-origin",
      });
      assertGeneration(activeGen);

      if (resp.status === 401) {
        resp.body?.cancel?.().catch(() => {});
        clearAuthState({ keepBoundPerson: true });
        notifyUnauthorized(401, "session_expired");
        return { ok: false, reason: "session_expired", status: 401, message: EXPIRED_SESSION_MESSAGE };
      }

      const payload = await parseResponse(resp, "Unable to restore your sign-in session.");
      assertGeneration(activeGen);

      const nextInfo = buildSessionInfo(payload);
      if (boundPersonId && nextInfo.personId && nextInfo.personId !== boundPersonId) {
        clearAuthState({ keepBoundPerson: true, lockPersonChanged: true });
        notifyUnauthorized(403, "person_changed");
        return {
          ok: false,
          reason: "person_changed",
          status: 403,
          message: PERSON_CHANGED_MESSAGE,
        };
      }

      if (payload.permanent_token_required) {
        clearAuthState({ keepBoundPerson: true });
        notifyUnauthorized(401, "enrollment_required");
        return {
          ok: false,
          reason: "enrollment_required",
          status: 401,
          message: EXPIRED_SESSION_MESSAGE,
        };
      }

      if (payload.user_bound === false) {
        clearAuthState({ keepBoundPerson: true });
        notifyUnauthorized(403, "not_registered");
        return {
          ok: false,
          reason: "not_registered",
          status: 403,
          message: NOT_REGISTERED_MESSAGE,
        };
      }

      if (boundPersonId && nextInfo.personId !== boundPersonId) {
        clearAuthState({ keepBoundPerson: true, lockPersonChanged: true });
        notifyUnauthorized(403, "person_changed");
        return {
          ok: false,
          reason: "person_changed",
          status: 403,
          message: PERSON_CHANGED_MESSAGE,
        };
      }

      const nextCsrf = String(payload.permission_csrf_token || "");
      if (!nextCsrf) {
        clearAuthState({ keepBoundPerson: true });
        notifyUnauthorized(401, "session_expired");
        return { ok: false, reason: "session_expired", status: 401, message: EXPIRED_SESSION_MESSAGE };
      }

      csrfToken = nextCsrf;
      sessionInfo = nextInfo;
      if (nextInfo.personId) boundPersonId = nextInfo.personId;
      notifySessionRestored();
      return { ok: true, csrfToken, session: nextInfo };
    })().finally(() => {
      if (sessionRefresh === entry) {
        sessionRefresh = null;
      }
    });

    sessionRefresh = entry;
    return entry.promise;
  }

  function needsSessionVerification({ requireCsrf = false } = {}) {
    return requireCsrf
      ? !csrfToken || Boolean(boundPersonId && !sessionInfo)
      : Boolean(boundPersonId && (!sessionInfo || !csrfToken));
  }

  async function ensureVerifiedSession({ requireCsrf = false, expectedGen = undefined } = {}) {
    assertNotPersonChanged();
    if (expectedGen !== undefined) {
      assertGeneration(expectedGen);
    }
    if (needsSessionVerification({ requireCsrf })) {
      const refreshed = await refreshSession();
      if (!refreshed.ok) {
        throw buildSessionError(refreshed.message, refreshed.status, refreshed.reason);
      }
      if (expectedGen !== undefined) {
        assertGeneration(expectedGen);
      }
    }
  }

  async function ensureSessionKey(expectedGen) {
    assertNotPersonChanged();
    const activeGen = expectedGen === undefined ? generation : expectedGen;
    assertGeneration(activeGen);
    if (needsSessionVerification({ requireCsrf: false })) {
      await ensureVerifiedSession({ requireCsrf: false, expectedGen: activeGen });
    }
    if (sessionKey) return sessionKey;
    if (sessionKeyLookup && sessionKeyLookup.generation === activeGen) {
      return sessionKeyLookup.promise;
    }

    const lookup = { generation: activeGen, promise: null };
    lookup.promise = (async () => {
      const listResp = await fetchImpl("/api/web-chat/sessions", {
        cache: "no-store",
        credentials: "same-origin",
      });
      assertGeneration(activeGen);
      const listPayload = await parseGatewayResponse(
        listResp,
        "Unable to load Web Chat sessions.",
        activeGen,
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
      assertGeneration(activeGen);
      const createdPayload = await parseGatewayResponse(
        createResp,
        "Unable to create a Web Chat session.",
        activeGen,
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
    clearAuthState({ keepBoundPerson: false });
    const activeGen = generation;

    const sessionResp = await fetchWithTimeout(
      "/api/web-chat/session",
      { cache: "no-store", credentials: "same-origin" },
      restoreTimeoutMs,
    );
    assertGeneration(activeGen);

    if (sessionResp.status === 401) {
      sessionResp.body?.cancel?.().catch(() => {});
      return { status: "unauthenticated", redirectUrl: SIGN_IN_REDIRECT_URL };
    }

    const payload = await parseGatewayResponse(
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

    const info = buildSessionInfo(payload);
    if (payload.user_bound === false) {
      return {
        status: "not_registered",
        redirectUrl: SIGN_IN_REDIRECT_URL,
        session: info,
      };
    }

    csrfToken = String(payload.permission_csrf_token || "");
    sessionInfo = info;
    boundPersonId = info.personId;
    lastUnauthorizedReason = "";

    const accessResp = await fetchImpl(`${KNOWLEDGE_API_BASE}/access`, {
      cache: "no-store",
      credentials: "same-origin",
    });
    assertGeneration(activeGen);
    if (accessResp.status === 401) {
      accessResp.body?.cancel?.().catch(() => {});
      clearAuthState({ keepBoundPerson: false });
      return { status: "unauthenticated", redirectUrl: SIGN_IN_REDIRECT_URL };
    }
    const accessPayload = await parseGatewayResponse(
      accessResp,
      "Could not check whether the Knowledge Base is enabled.",
      activeGen,
    );
    if (accessPayload.enabled !== true) {
      return { status: "knowledge_disabled", session: sessionInfo };
    }

    let resolvedKey;
    try {
      resolvedKey = await ensureSessionKey(activeGen);
    } catch (err) {
      if (err?.status === 403 && !info.personId) {
        clearAuthState({ keepBoundPerson: false });
        return {
          status: "not_registered",
          redirectUrl: SIGN_IN_REDIRECT_URL,
          session: info,
        };
      }
      throw err;
    }
    return {
      status: "ready",
      session: sessionInfo,
      personId: sessionInfo.personId,
      sessionKey: resolvedKey,
    };
  }

  async function getJson(path, params = {}, fallbackMessage = "Request failed.", { signal } = {}) {
    assertNotPersonChanged();
    for (let attempt = 0; attempt < 2; attempt += 1) {
      assertNotPersonChanged();
      const activeGen = generation;
      if (needsSessionVerification({ requireCsrf: false })) {
        await ensureVerifiedSession({ requireCsrf: false, expectedGen: activeGen });
      }
      const key = await ensureSessionKey(activeGen);
      assertGeneration(activeGen);
      const qs = new URLSearchParams({ session_key: key });
      for (const [k, v] of Object.entries(params)) {
        if (v !== undefined && v !== null && v !== "") {
          qs.set(k, String(v));
        }
      }
      const fetchOpts = { cache: "no-store", credentials: "same-origin" };
      if (signal) fetchOpts.signal = signal;
      const response = await fetchImpl(`${path}?${qs.toString()}`, fetchOpts);
      assertGeneration(activeGen);
      try {
        const data = await parseGatewayResponse(response, fallbackMessage, activeGen);
        notifySessionRestored();
        return data;
      } catch (err) {
        // Plain-text 404 ("Thread not found.") can mean another person signed in or the thread was dropped (C69).
        if (attempt === 0 && err?.status === 404 && !err.code) {
          const refreshed = await refreshSession();
          if (!refreshed.ok) {
            throw buildSessionError(refreshed.message, refreshed.status, refreshed.reason);
          }
          sessionKey = "";
          sessionKeyLookup = null;
          continue;
        }
        throw err;
      }
    }
    throw new Error(fallbackMessage);
  }

  async function postJson(path, body = {}, fallbackMessage = "Save failed.", { signal } = {}) {
    assertNotPersonChanged();
    for (let attempt = 0; attempt < 2; attempt += 1) {
      assertNotPersonChanged();
      const activeGen = generation;
      if (needsSessionVerification({ requireCsrf: true })) {
        await ensureVerifiedSession({ requireCsrf: true, expectedGen: activeGen });
      }
      const key = await ensureSessionKey(activeGen);
      assertGeneration(activeGen);
      const fetchOpts = {
        method: "POST",
        credentials: "same-origin",
        headers: {
          "Content-Type": "application/json",
          [CSRF_HEADER]: csrfToken,
        },
        body: JSON.stringify({ ...body, session_key: key }),
      };
      if (signal) fetchOpts.signal = signal;
      const response = await fetchImpl(path, fetchOpts);
      assertGeneration(activeGen);
      try {
        const data = await parseGatewayResponse(response, fallbackMessage, activeGen);
        notifySessionRestored();
        return data;
      } catch (err) {
        // Plain-text 403 (no JSON error.code) indicates a stale CSRF token from a cross-tab re-sign-in (C69).
        if (attempt === 0 && err?.status === 403 && !err.code) {
          const refreshed = await refreshSession();
          if (!refreshed.ok) {
            throw buildSessionError(refreshed.message, refreshed.status, refreshed.reason);
          }
          continue;
        }
        throw err;
      }
    }
    throw new Error(fallbackMessage);
  }

  async function downloadExport({
    format = "markdown",
    space = "team",
    includeArchived = false,
    includeNotes = true,
    signal,
  } = {}) {
    assertNotPersonChanged();
    for (let attempt = 0; attempt < 2; attempt += 1) {
      assertNotPersonChanged();
      const activeGen = generation;
      if (needsSessionVerification({ requireCsrf: false })) {
        await ensureVerifiedSession({ requireCsrf: false, expectedGen: activeGen });
      }
      const key = await ensureSessionKey(activeGen);
      assertGeneration(activeGen);
      const qs = new URLSearchParams({
        session_key: key,
        format: String(format),
        space: String(space),
        include_archived: includeArchived ? "true" : "false",
        include_notes: includeNotes ? "true" : "false",
      });
      const fetchOpts = { cache: "no-store", credentials: "same-origin" };
      if (signal) fetchOpts.signal = signal;
      const response = await fetchImpl(`${KNOWLEDGE_API_BASE}/export?${qs.toString()}`, fetchOpts);
      assertGeneration(activeGen);
      if (!response.ok) {
        try {
          await parseGatewayResponse(response, "Could not build the Knowledge Base export.", activeGen);
        } catch (err) {
          if (attempt === 0 && err?.status === 404 && !err.code) {
            const refreshed = await refreshSession();
            if (!refreshed.ok) {
              throw buildSessionError(refreshed.message, refreshed.status, refreshed.reason);
            }
            sessionKey = "";
            sessionKeyLookup = null;
            continue;
          }
          throw err;
        }
      }
      const blob = await response.blob();
      assertGeneration(activeGen);
      notifySessionRestored();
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
    throw new Error("Could not build the Knowledge Base export.");
  }

  return {
    bootstrap,
    ensureSessionKey,
    refreshSession,
    reset: () => clearAuthState({ keepBoundPerson: false }),
    getSessionInfo: () => sessionInfo,
    getSessionKey: () => sessionKey,
    hasCsrfToken: () => Boolean(csrfToken),

    listPages: ({ space = "team", status = "active", query = "", offset = 0, signal } = {}) =>
      getJson(
        `${KNOWLEDGE_API_BASE}/pages`,
        { space, status, query, offset },
        "Could not load the page list.",
        { signal },
      ),
    readPage: (space, slug, { revision, signal } = {}) =>
      getJson(
        encodePagePath(space, slug),
        revision ? { revision } : {},
        "Could not load this page.",
        { signal },
      ),
    pageHistory: (space, slug, { signal } = {}) =>
      getJson(
        encodePagePath(space, slug, "/history"),
        {},
        "Could not load page history.",
        { signal },
      ),
    createPage: (space, payload, { signal } = {}) =>
      postJson(
        `${KNOWLEDGE_API_BASE}/pages/${encodeURIComponent(String(space))}`,
        payload,
        "The page was not created.",
        { signal },
      ),
    savePage: (space, slug, payload, { signal } = {}) =>
      postJson(encodePagePath(space, slug, "/save"), payload, "The page was not saved.", { signal }),
    addNote: (space, slug, { note, confirm_review = false }, { signal } = {}) =>
      postJson(
        encodePagePath(space, slug, "/notes"),
        { note, confirm_review },
        "The note was not added.",
        { signal },
      ),
    archivePage: (space, slug, { base_revision }, { signal } = {}) =>
      postJson(
        encodePagePath(space, slug, "/archive"),
        { base_revision },
        "The page was not archived.",
        { signal },
      ),
    revertPage: (space, slug, { revision, base_revision }, { signal } = {}) =>
      postJson(
        encodePagePath(space, slug, "/revert"),
        { revision, base_revision },
        "The page was not reverted.",
        { signal },
      ),
    counts: ({ signal } = {}) =>
      getJson(`${KNOWLEDGE_API_BASE}/counts`, {}, "Could not read waiting proposal counts.", {
        signal,
      }),
    getAdvanceApproval: ({ signal } = {}) =>
      getJson(
        `${KNOWLEDGE_API_BASE}/advance-approval`,
        {},
        "Could not read the Publishing without asking setting.",
        { signal },
      ),
    setAdvanceApproval: (on, { signal } = {}) =>
      postJson(
        `${KNOWLEDGE_API_BASE}/advance-approval`,
        { on: Boolean(on) },
        "The setting was not changed.",
        { signal },
      ),
    listContributions: ({ offset = 0, signal } = {}) =>
      getJson(
        `${KNOWLEDGE_API_BASE}/contributions`,
        { offset },
        "Could not load waiting proposals.",
        { signal },
      ),
    readContribution: (id, { signal } = {}) =>
      getJson(
        `${KNOWLEDGE_API_BASE}/contributions/${encodeURIComponent(String(id))}`,
        {},
        "Could not load this proposal.",
        { signal },
      ),
    publishContribution: (id, payload = {}, { signal } = {}) =>
      postJson(
        `${KNOWLEDGE_API_BASE}/contributions/${encodeURIComponent(String(id))}/publish`,
        payload,
        "The proposal was not published.",
        { signal },
      ),
    withdrawContribution: (id, payload = {}, { signal } = {}) =>
      postJson(
        `${KNOWLEDGE_API_BASE}/contributions/${encodeURIComponent(String(id))}/withdraw`,
        payload,
        "The proposal was not withdrawn.",
        { signal },
      ),
    health: ({ space = "team", refresh = false, signal } = {}) =>
      getJson(
        `${KNOWLEDGE_API_BASE}/health`,
        { space, refresh: refresh ? "true" : "false" },
        "Could not load Wiki Health.",
        { signal },
      ),
    downloadExport,
  };
}
