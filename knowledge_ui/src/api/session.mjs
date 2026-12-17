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
export const ASK_THREAD_BASE_TITLE = "Ask · Knowledge";
export const ASK_SESSION_STORAGE_KEY = "ua.knowledge.ask.thread.v1";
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

function resolveAskStorage(explicitStorage) {
  if (explicitStorage !== undefined) return explicitStorage;
  try {
    return globalThis.sessionStorage || null;
  } catch {
    return null;
  }
}

function generateClientRequestId() {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return `kb-ask-${globalThis.crypto.randomUUID()}`;
  }
  return `kb-ask-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export function createKnowledgeApiClient({
  fetchImpl = globalThis.fetch?.bind(globalThis),
  onUnauthorized = null,
  onSessionRestored = null,
  restoreTimeoutMs = SESSION_RESTORE_TIMEOUT_MS,
  askStorage = undefined,
  eventSourceFactory = null,
} = {}) {
  if (typeof fetchImpl !== "function") {
    throw new Error("A fetch implementation is required.");
  }

  const resolvedAskStorage = resolveAskStorage(askStorage);

  let generation = 0;
  let csrfToken = "";
  let sessionKey = "";
  let sessionInfo = null;
  let boundPersonId = "";
  let personChangedLocked = false;
  let lastUnauthorizedReason = "";
  let sessionKeyLookup = null;
  let sessionRefresh = null;
  let askSessionKey = "";
  let askThreadTitle = ASK_THREAD_BASE_TITLE;
  let askSessionLookup = null;
  let lastAskEventCursor = "";

  function readStoredAskThread(expectedPersonId) {
    if (!resolvedAskStorage || !expectedPersonId) return null;
    try {
      const raw = resolvedAskStorage.getItem(ASK_SESSION_STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (
        !parsed ||
        typeof parsed !== "object" ||
        String(parsed.personId || "") !== String(expectedPersonId)
      ) {
        return null;
      }
      const storedKey = String(parsed.sessionKey || "").trim();
      if (!storedKey) return null;
      const storedTitle = String(parsed.title || ASK_THREAD_BASE_TITLE).trim() || ASK_THREAD_BASE_TITLE;
      return { sessionKey: storedKey, title: storedTitle };
    } catch {
      return null;
    }
  }

  function writeStoredAskThread(personId, key, title) {
    if (!resolvedAskStorage || !personId || !key) return;
    try {
      resolvedAskStorage.setItem(
        ASK_SESSION_STORAGE_KEY,
        JSON.stringify({
          personId: String(personId),
          sessionKey: String(key),
          title: String(title || ASK_THREAD_BASE_TITLE),
        }),
      );
    } catch {
      // Ignore storage quota or private-mode restrictions.
    }
  }

  function clearStoredAskThread() {
    if (!resolvedAskStorage) return;
    try {
      resolvedAskStorage.removeItem(ASK_SESSION_STORAGE_KEY);
    } catch {
      // Ignore storage access restrictions.
    }
  }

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

  function clearAuthState({
    keepBoundPerson = false,
    lockPersonChanged = false,
    clearAskStorage = false,
  } = {}) {
    generation += 1;
    csrfToken = "";
    sessionKey = "";
    sessionInfo = null;
    sessionKeyLookup = null;
    sessionRefresh = null;
    askSessionKey = "";
    askThreadTitle = ASK_THREAD_BASE_TITLE;
    askSessionLookup = null;
    lastAskEventCursor = "";
    if (lockPersonChanged || clearAskStorage) {
      clearStoredAskThread();
    }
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

  function findActiveAskThread(sessions) {
    if (!Array.isArray(sessions)) return null;
    for (const row of sessions) {
      if (!row || typeof row !== "object") continue;
      if (row.archived === true) continue;
      const key = String(row.session_key || "").trim();
      const alias = String(row.session_alias || "").trim();
      if (key && alias === ASK_THREAD_BASE_TITLE) {
        return { sessionKey: key, title: ASK_THREAD_BASE_TITLE };
      }
    }
    return null;
  }

  async function listWebChatSessions(activeGen) {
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
    const sessions = Array.isArray(listPayload?.sessions) ? listPayload.sessions : [];
    const eventCursor = String(listPayload?.event_cursor || "").trim();
    return { sessions, eventCursor };
  }

  async function archiveAskSpareSession(key, activeGen) {
    if (!key) return;
    const resp = await fetchImpl(
      `/api/web-chat/sessions/${encodeURIComponent(key)}/archive`,
      {
        method: "POST",
        credentials: "same-origin",
      },
    );
    assertGeneration(activeGen);
    if (resp.status === 401) {
      await parseGatewayResponse(resp, EXPIRED_SESSION_MESSAGE, activeGen);
    }
    resp.body?.cancel?.().catch(() => {});
  }

  async function renameAskSessionPlain(key, activeGen) {
    const patchResp = await fetchImpl(
      `/api/web-chat/sessions/${encodeURIComponent(key)}`,
      {
        method: "PATCH",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_alias: ASK_THREAD_BASE_TITLE }),
      },
    );
    assertGeneration(activeGen);
    if (patchResp.status === 409) {
      patchResp.body?.cancel?.().catch(() => {});
      return { status: "conflict" };
    }
    if (patchResp.ok) {
      await parseGatewayResponse(patchResp, "Unable to name the Ask thread.", activeGen);
      return { status: "ok" };
    }
    if (patchResp.status === 401) {
      await parseGatewayResponse(patchResp, EXPIRED_SESSION_MESSAGE, activeGen);
    }
    patchResp.body?.cancel?.().catch(() => {});
    return { status: "error" };
  }

  /**
   * Resolves the person's dedicated `/knowledge` Ask thread by its exact unique
   * alias (`'Ask · Knowledge'`) via `GET /api/web-chat/sessions` (C09, C48).
   *
   * - Never reuses an unnamed or differently-named general Web Chat thread.
   * - When `createIfMissing` is false (e.g. opening Ask before sending), returns
   *   `sessionKey: ""` if no `'Ask · Knowledge'` thread exists yet.
   * - When `createIfMissing` is true (first send), creates a thread and renames
   *   it to `'Ask · Knowledge'`. On `409` (another tab won the race), re-lists
   *   sessions, adopts the winner, and archives the spare thread via
   *   `POST /api/web-chat/sessions/{key}/archive`.
   */
  async function ensureAskSessionKey({ createIfMissing = true, expectedGen = undefined } = {}) {
    assertNotPersonChanged();
    const activeGen = expectedGen === undefined ? generation : expectedGen;
    assertGeneration(activeGen);
    if (needsSessionVerification({ requireCsrf: false })) {
      await ensureVerifiedSession({ requireCsrf: false, expectedGen: activeGen });
    }
    if (askSessionKey) {
      return {
        sessionKey: askSessionKey,
        title: ASK_THREAD_BASE_TITLE,
        created: false,
        eventCursor: lastAskEventCursor,
      };
    }
    if (askSessionLookup && askSessionLookup.generation === activeGen) {
      if (askSessionLookup.createIfMissing || !createIfMissing) {
        return askSessionLookup.promise;
      }
      const existingResult = await askSessionLookup.promise;
      assertGeneration(activeGen);
      if (existingResult?.sessionKey) {
        return existingResult;
      }
      if (askSessionKey) {
        return {
          sessionKey: askSessionKey,
          title: ASK_THREAD_BASE_TITLE,
          created: false,
          eventCursor: lastAskEventCursor,
        };
      }
      if (askSessionLookup && askSessionLookup.generation === activeGen && askSessionLookup.createIfMissing) {
        return askSessionLookup.promise;
      }
    }

    const lookup = { generation: activeGen, createIfMissing: Boolean(createIfMissing), promise: null };
    lookup.promise = (async () => {
      const { sessions, eventCursor } = await listWebChatSessions(activeGen);
      if (eventCursor) lastAskEventCursor = eventCursor;

      const stored = readStoredAskThread(boundPersonId);
      const existing = findActiveAskThread(sessions);

      const storedMissing = Boolean(stored && (!existing || existing.sessionKey !== stored.sessionKey));
      const bootstrapSessionMissing = Boolean(
        sessionKey && !sessions.some(row => String(row?.session_key || "").trim() === sessionKey),
      );
      if (storedMissing || bootstrapSessionMissing) {
        const refreshed = await refreshSession();
        if (!refreshed.ok) {
          throw buildSessionError(refreshed.message, refreshed.status, refreshed.reason);
        }
        assertGeneration(activeGen);
      }

      if (existing) {
        askSessionKey = existing.sessionKey;
        askThreadTitle = ASK_THREAD_BASE_TITLE;
        writeStoredAskThread(boundPersonId, existing.sessionKey, ASK_THREAD_BASE_TITLE);
        return {
          sessionKey: existing.sessionKey,
          title: ASK_THREAD_BASE_TITLE,
          created: false,
          eventCursor: lastAskEventCursor,
        };
      }

      if (stored) {
        clearStoredAskThread();
      }
      if (!createIfMissing) {
        return {
          sessionKey: "",
          title: ASK_THREAD_BASE_TITLE,
          created: false,
          eventCursor: lastAskEventCursor,
        };
      }

      const createResp = await fetchImpl("/api/web-chat/sessions", {
        method: "POST",
        credentials: "same-origin",
      });
      assertGeneration(activeGen);
      const createdPayload = await parseGatewayResponse(
        createResp,
        "Unable to start an Ask thread.",
        activeGen,
      );
      const createdKey = String(createdPayload?.session?.session_key || "").trim();
      if (!createdKey) {
        throw new Error("The gateway did not return a session key for Ask.");
      }
      const createdCursor = String(createdPayload?.event_cursor || "").trim();
      if (createdCursor) lastAskEventCursor = createdCursor;

      const renamed = await renameAskSessionPlain(createdKey, activeGen);
      assertGeneration(activeGen);
      if (renamed.status === "conflict") {
        const { sessions: retrySessions, eventCursor: retryCursor } = await listWebChatSessions(activeGen);
        if (retryCursor) lastAskEventCursor = retryCursor;
        const winner = findActiveAskThread(retrySessions);
        if (winner && winner.sessionKey !== createdKey) {
          await archiveAskSpareSession(createdKey, activeGen);
          askSessionKey = winner.sessionKey;
          askThreadTitle = ASK_THREAD_BASE_TITLE;
          writeStoredAskThread(boundPersonId, winner.sessionKey, ASK_THREAD_BASE_TITLE);
          return {
            sessionKey: winner.sessionKey,
            title: ASK_THREAD_BASE_TITLE,
            created: false,
            eventCursor: lastAskEventCursor,
          };
        }
        const retryRename = await renameAskSessionPlain(createdKey, activeGen);
        assertGeneration(activeGen);
        if (retryRename.status !== "ok") {
          await archiveAskSpareSession(createdKey, activeGen);
          throw buildSessionError(
            "Could not reuse or create the Ask thread. Please try again.",
            409,
            "ask_thread_conflict",
          );
        }
      }

      askSessionKey = createdKey;
      askThreadTitle = ASK_THREAD_BASE_TITLE;
      writeStoredAskThread(boundPersonId, createdKey, ASK_THREAD_BASE_TITLE);
      return {
        sessionKey: createdKey,
        title: ASK_THREAD_BASE_TITLE,
        created: true,
        eventCursor: lastAskEventCursor,
      };
    })().finally(() => {
      if (askSessionLookup === lookup) {
        askSessionLookup = null;
      }
    });

    askSessionLookup = lookup;
    return lookup.promise;
  }

  async function sendAskMessage({
    message,
    clientRequestId = "",
    knowledgeView = null,
    signal,
  } = {}) {
    assertNotPersonChanged();
    const requestId = String(clientRequestId || "").trim() || generateClientRequestId();
    for (let attempt = 0; attempt < 2; attempt += 1) {
      assertNotPersonChanged();
      const activeGen = generation;
      if (needsSessionVerification({ requireCsrf: false })) {
        await ensureVerifiedSession({ requireCsrf: false, expectedGen: activeGen });
      }
      const { sessionKey: askKey } = await ensureAskSessionKey({ expectedGen: activeGen });
      assertGeneration(activeGen);

      const body = {
        message: String(message ?? ""),
        session_key: askKey,
        client_request_id: requestId,
      };
      if (knowledgeView && typeof knowledgeView === "object") {
        body.knowledge_view = knowledgeView;
      }
      const headers = { "Content-Type": "application/json" };
      if (csrfToken) headers[CSRF_HEADER] = csrfToken;
      const fetchOpts = {
        method: "POST",
        credentials: "same-origin",
        headers,
        body: JSON.stringify(body),
      };
      if (signal) fetchOpts.signal = signal;

      const response = await fetchImpl("/api/web-chat/chat", fetchOpts);
      assertGeneration(activeGen);
      try {
        const data = await parseGatewayResponse(
          response,
          "Could not send your question.",
          activeGen,
        );
        if (data?.event_cursor) lastAskEventCursor = String(data.event_cursor);
        notifySessionRestored();
        return data;
      } catch (err) {
        if (attempt === 0 && err?.status === 404 && !err.code) {
          const refreshed = await refreshSession();
          if (!refreshed.ok) {
            throw buildSessionError(refreshed.message, refreshed.status, refreshed.reason);
          }
          askSessionKey = "";
          askSessionLookup = null;
          clearStoredAskThread();
          continue;
        }
        throw err;
      }
    }
    throw new Error("Could not send your question.");
  }

  async function getAskMessages({ limit = 50, before = "", createIfMissing = false, signal } = {}) {
    assertNotPersonChanged();
    const activeGen = generation;
    if (needsSessionVerification({ requireCsrf: false })) {
      await ensureVerifiedSession({ requireCsrf: false, expectedGen: activeGen });
    }
    const { sessionKey: askKey, eventCursor } = await ensureAskSessionKey({
      createIfMissing,
      expectedGen: activeGen,
    });
    assertGeneration(activeGen);
    if (!askKey) {
      return { status: "ok", messages: [], has_more: false, event_cursor: eventCursor || "" };
    }
    const qs = new URLSearchParams({ limit: String(limit) });
    if (before) qs.set("before", String(before));
    const fetchOpts = { cache: "no-store", credentials: "same-origin" };
    if (signal) fetchOpts.signal = signal;
    const response = await fetchImpl(
      `/api/web-chat/sessions/${encodeURIComponent(askKey)}/messages?${qs.toString()}`,
      fetchOpts,
    );
    assertGeneration(activeGen);
    try {
      const data = await parseGatewayResponse(
        response,
        "Could not load Ask messages.",
        activeGen,
      );
      if (data?.event_cursor) lastAskEventCursor = String(data.event_cursor);
      notifySessionRestored();
      return data;
    } catch (err) {
      if (err?.status === 404 && !err.code) {
        const refreshed = await refreshSession();
        if (!refreshed.ok) {
          throw buildSessionError(refreshed.message, refreshed.status, refreshed.reason);
        }
        askSessionKey = "";
        askSessionLookup = null;
        clearStoredAskThread();
      }
      throw err;
    }
  }

  async function getAskLiveProgress({ createIfMissing = false, signal } = {}) {
    assertNotPersonChanged();
    const activeGen = generation;
    if (needsSessionVerification({ requireCsrf: false })) {
      await ensureVerifiedSession({ requireCsrf: false, expectedGen: activeGen });
    }
    const { sessionKey: askKey } = await ensureAskSessionKey({
      createIfMissing,
      expectedGen: activeGen,
    });
    assertGeneration(activeGen);
    if (!askKey) {
      return { status: "ok", active: false, steps: [] };
    }
    const fetchOpts = { cache: "no-store", credentials: "same-origin" };
    if (signal) fetchOpts.signal = signal;
    const response = await fetchImpl(
      `/api/web-chat/sessions/${encodeURIComponent(askKey)}/live-progress`,
      fetchOpts,
    );
    assertGeneration(activeGen);
    try {
      const data = await parseGatewayResponse(
        response,
        "Could not read live progress.",
        activeGen,
      );
      notifySessionRestored();
      return data;
    } catch (err) {
      if (err?.status === 404 && !err.code) {
        const refreshed = await refreshSession();
        if (!refreshed.ok) {
          throw buildSessionError(refreshed.message, refreshed.status, refreshed.reason);
        }
        askSessionKey = "";
        askSessionLookup = null;
        clearStoredAskThread();
      }
      throw err;
    }
  }

  function subscribeAskEvents({
    afterCursor = "",
    onPage = null,
    onCursorReset = null,
    onStatus = null,
    onUnauthorizedEvent = null,
  } = {}) {
    const activeGen = generation;
    const factory =
      typeof eventSourceFactory === "function"
        ? eventSourceFactory
        : url =>
            typeof globalThis.EventSource === "function"
              ? new globalThis.EventSource(url)
              : null;
    const url = `/api/web-chat/events/stream?after=${encodeURIComponent(String(afterCursor || ""))}`;
    let source = null;
    try {
      source = factory(url);
    } catch {
      source = null;
    }
    if (!source) {
      onStatus?.("unsupported");
      return { close() {} };
    }

    let closed = false;
    const isCurrent = () => !closed && generation === activeGen;
    onStatus?.("connecting");

    source.onmessage = event => {
      if (!isCurrent()) return;
      try {
        const payload = JSON.parse(String(event?.data || "{}"));
        if (payload.status === "cursor_reset_required") {
          onCursorReset?.(payload);
          return;
        }
        if (payload.status === "ok" && Array.isArray(payload.messages)) {
          onStatus?.("connected");
          onPage?.(payload);
        }
      } catch {
        onStatus?.("error");
      }
    };

    source.onerror = () => {
      if (!isCurrent()) return;
      onStatus?.("reconnecting");
    };

    if (typeof source.addEventListener === "function") {
      source.addEventListener("unauthorized", () => {
        if (!isCurrent()) return;
        closed = true;
        try {
          source.close?.();
        } catch {
          // Ignore close errors.
        }
        handleUnauthorizedResponse(activeGen, { status: 401 });
        onUnauthorizedEvent?.();
      });
    }

    return {
      close() {
        closed = true;
        try {
          source.close?.();
        } catch {
          // Ignore close errors.
        }
      },
    };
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
      clearStoredAskThread();
      return { status: "unauthenticated", redirectUrl: SIGN_IN_REDIRECT_URL };
    }

    const payload = await parseGatewayResponse(
      sessionResp,
      "Unable to restore your sign-in session.",
      activeGen,
    );
    if (payload.permanent_token_required) {
      clearStoredAskThread();
      return {
        status: "enrollment_required",
        redirectUrl: SIGN_IN_REDIRECT_URL,
        session: payload,
      };
    }

    const info = buildSessionInfo(payload);
    if (payload.user_bound === false) {
      clearStoredAskThread();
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
    if (!readStoredAskThread(boundPersonId)) {
      clearStoredAskThread();
    }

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
    ensureAskSessionKey,
    findAskSessionKey: () => ensureAskSessionKey({ createIfMissing: false }),
    refreshSession,
    reset: () => clearAuthState({ keepBoundPerson: false, clearAskStorage: true }),
    getSessionInfo: () => sessionInfo,
    getSessionKey: () => sessionKey,
    getAskSessionKey: () => askSessionKey,
    getAskThreadTitle: () => askThreadTitle,
    hasCsrfToken: () => Boolean(csrfToken),
    sendAskMessage,
    getAskMessages,
    getAskLiveProgress,
    subscribeAskEvents,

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
