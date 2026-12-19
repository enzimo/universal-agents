/**
 * Live TeamLead working/thinking and delegation progress bubble for Web Chat.
 *
 * Polls GET /api/web-chat/sessions/<session_key>/live-progress only while the
 * browser toggle is enabled, the person is signed in, the page is visible, and
 * the currently viewed thread is busy. Renders all server text via textContent
 * and static SVG icons via createElementNS so no markup injection is possible.
 */

export const LIVE_WORKING_STATUS_STORAGE_KEY = "ua.webchat.liveWorkingStatus.v1";
export const DEFAULT_POLL_INTERVAL_MS = 2000;
export const MAX_BACKOFF_INTERVAL_MS = 16000;
export const LIVE_PROGRESS_MAX_STEPS = 30;
export const LIVE_PROGRESS_THINKING_MAX_CHARS = 1600;
export const WAIT_ELAPSED_REFRESH_INTERVAL_MS = 15000;

const SVG_NS = "http://www.w3.org/2000/svg";
const TOP_FADE_THRESHOLD_PX = 2;
const BOTTOM_FOLLOW_THRESHOLD_PX = 14;
const TERMINAL_OR_RESUMED_STAGES = new Set(["completed", "failed", "cancelled", "synthesizing"]);
const FALLBACK_STEP_ID_PREFIX = "tp:";

/** Read the per-browser Live Working Status preference (default ON). */
export function readLiveWorkingStatusPreference(storage = defaultStorage()) {
  if (!storage || typeof storage.getItem !== "function") {
    return true;
  }
  try {
    const raw = storage.getItem(LIVE_WORKING_STATUS_STORAGE_KEY);
    if (raw === null || raw === undefined || raw === "") {
      return true;
    }
    const normalized = String(raw).trim().toLowerCase();
    return !(normalized === "false" || normalized === "0" || normalized === "off");
  } catch {
    return true;
  }
}

/** Persist the per-browser Live Working Status preference. */
export function writeLiveWorkingStatusPreference(enabled, storage = defaultStorage()) {
  const next = Boolean(enabled);
  if (!storage || typeof storage.setItem !== "function") {
    return next;
  }
  try {
    storage.setItem(LIVE_WORKING_STATUS_STORAGE_KEY, next ? "true" : "false");
  } catch {
    // Ignore storage quota / private-browsing errors and keep in-memory state.
  }
  return next;
}

/** Format delegation counts in plain language ("Delegated work to N agents · Responded: X/N"). */
export function formatDelegationStatus(delegatedTotal, delegatedResponded) {
  const total = Math.max(0, Math.floor(Number(delegatedTotal) || 0));
  if (total <= 0) {
    return null;
  }
  const responded = Math.min(total, Math.max(0, Math.floor(Number(delegatedResponded) || 0)));
  const totalLabel = total === 1
    ? "Delegated work to 1 agent"
    : `Delegated work to ${total} agents`;
  const respondedLabel = `Responded: ${responded}/${total}`;
  return {
    total,
    responded,
    totalLabel,
    respondedLabel,
    text: `${totalLabel} · ${respondedLabel}`,
  };
}

/**
 * Format elapsed delegation wait duration in gentle minutes/hours:
 * '< 1m', '1m', '12m', '1h 05m'. Returns '' when createdAt is absent or invalid.
 */
export function formatWaitElapsed(createdAt, nowMs = Date.now()) {
  const startedMs = typeof createdAt === "number"
    ? createdAt
    : Date.parse(String(createdAt || "").trim());
  if (!Number.isFinite(startedMs) || !Number.isFinite(Number(nowMs))) {
    return "";
  }
  const elapsedSeconds = Math.max(0, Math.floor((Number(nowMs) - startedMs) / 1000));
  const totalMinutes = Math.floor(elapsedSeconds / 60);
  if (totalMinutes < 1) {
    return "< 1m";
  }
  if (totalMinutes < 60) {
    return `${totalMinutes}m`;
  }
  const hours = Math.floor(totalMinutes / 60);
  const minutes = totalMinutes % 60;
  return `${hours}h ${String(minutes).padStart(2, "0")}m`;
}

function hasValidTimestamp(createdAt) {
  const startedMs = typeof createdAt === "number"
    ? createdAt
    : Date.parse(String(createdAt || "").trim());
  return Number.isFinite(startedMs);
}

/**
 * Identify the active collector-backed `waiting_on_agent` step eligible for the
 * gentle elapsed timer. Skips synthesized `tasks_progress` fallback steps (`tp:*`)
 * whose timestamp tracks last activity rather than wait start (C05), and returns
 * null once waiting ends or a later phase supersedes it.
 */
export function findActiveWaitingStepId(snapshot) {
  if (!snapshot || !snapshot.active || !Array.isArray(snapshot.steps) || !snapshot.steps.length) {
    return null;
  }
  const source = String(snapshot.source || "").trim().toLowerCase();
  if (source === "tasks_progress") {
    return null;
  }
  const snapshotStage = String(snapshot.stage || "").trim().toLowerCase();
  if (TERMINAL_OR_RESUMED_STAGES.has(snapshotStage)) {
    return null;
  }
  for (let idx = snapshot.steps.length - 1; idx >= 0; idx -= 1) {
    const step = snapshot.steps[idx];
    if (!step) {
      continue;
    }
    const activityType = String(step.activityType || step.activity_type || "").trim().toLowerCase();
    const stepStage = String(step.stage || "").trim().toLowerCase();
    if (activityType === "thinking" && snapshotStage === "waiting" && stepStage === "waiting") {
      continue;
    }
    if (activityType !== "waiting_on_agent") {
      return null;
    }
    const stepId = String(step.id || "");
    if (!stepId || stepId.startsWith(FALLBACK_STEP_ID_PREFIX)) {
      return null;
    }
    const createdAt = step.createdAt !== undefined ? step.createdAt : step.created_at;
    return hasValidTimestamp(createdAt) ? stepId : null;
  }
  return null;
}

function defaultStorage() {
  try {
    return typeof window !== "undefined" ? window.localStorage : null;
  } catch {
    return null;
  }
}

function createSvgIcon(documentRef, kind) {
  const svg = documentRef.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("width", "14");
  svg.setAttribute("height", "14");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.5");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  svg.classList.add("live-progress-icon", `is-${kind}`);

  const append = (tag, attrs) => {
    const el = documentRef.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
    svg.appendChild(el);
  };

  if (kind === "thinking") {
    // Minimal sparkle / thought glyph
    append("path", { d: "M8 2.2v2.1M8 11.7v2.1M2.2 8h2.1M11.7 8h2.1" });
    append("circle", { cx: 8, cy: 8, r: 2.1 });
  } else if (kind === "delegation") {
    // Branching agents glyph
    append("circle", { cx: 4, cy: 4, r: 1.6 });
    append("circle", { cx: 12, cy: 4, r: 1.6 });
    append("circle", { cx: 8, cy: 12, r: 1.6 });
    append("path", { d: "M5.2 5.2L7.2 10.5M10.8 5.2L8.8 10.5" });
  } else {
    // Minimal chevron/step glyph
    append("path", { d: "M5.5 3.5L10.5 8L5.5 12.5" });
  }
  return svg;
}

function normalizeStep(rawStep, index) {
  if (!rawStep || typeof rawStep !== "object") {
    return null;
  }
  const summary = String(rawStep.summary || "").trim();
  if (!summary) {
    return null;
  }
  const rawKind = String(rawStep.kind || "step").trim().toLowerCase();
  const kind = rawKind === "thinking" || rawKind === "delegation" ? rawKind : "step";
  const id = String(rawStep.id || `step-${index}`).trim() || `step-${index}`;
  const activityType = String(rawStep.activity_type || "").trim();
  const stage = String(rawStep.stage || "").trim().toLowerCase();
  const createdAt = String(rawStep.created_at || "").trim();
  return { id, kind, activityType, stage, createdAt, summary };
}

function mergeThinkingSummary(existing, incoming, maxChars = LIVE_PROGRESS_THINKING_MAX_CHARS) {
  const left = String(existing || "").trim();
  const right = String(incoming || "").trim();
  if (!right) {
    return left;
  }
  let combined;
  if (!left || right === left) {
    combined = right;
  } else if (left.endsWith(right) && right.length >= 16) {
    combined = left;
  } else {
    combined = `${left} ${right}`;
  }
  if (combined.length <= maxChars) {
    return combined;
  }
  const keepLen = Math.max(1, maxChars - 2);
  let tail = combined.slice(-keepLen);
  const firstSpace = tail.indexOf(" ");
  if (firstSpace > 0 && firstSpace < Math.floor(keepLen / 2)) {
    tail = tail.slice(firstSpace + 1);
  }
  return `… ${tail.trimStart()}`;
}

function normalizeSnapshot(payload) {
  if (!payload || typeof payload !== "object") {
    return null;
  }
  const active = Boolean(payload.active);
  const rawSteps = Array.isArray(payload.steps) ? payload.steps : [];
  const steps = [];
  rawSteps.forEach((item, index) => {
    const normalized = normalizeStep(item, index);
    if (!normalized) {
      return;
    }
    const previous = steps.length ? steps[steps.length - 1] : null;
    if (previous && previous.kind === "thinking" && normalized.kind === "thinking") {
      // Coalesce consecutive thinking chunks between tool/delegation phases so streamed
      // sentence fragments stay on one flowing line and update in place without delay.
      steps[steps.length - 1] = {
        ...previous,
        stage: normalized.stage || previous.stage,
        summary: mergeThinkingSummary(previous.summary, normalized.summary),
      };
      return;
    }
    steps.push(normalized);
  });
  // Enforce the explicit client-side 30-step cap here so renderSnapshot only
  // receives bounded snapshots (C11).
  const boundedSteps = steps.length > LIVE_PROGRESS_MAX_STEPS
    ? steps.slice(-LIVE_PROGRESS_MAX_STEPS)
    : steps;
  const delegatedTotal = Math.max(0, Math.floor(Number(payload.delegated_total) || 0));
  const delegatedResponded = Math.min(
    delegatedTotal,
    Math.max(0, Math.floor(Number(payload.delegated_responded) || 0)),
  );
  return {
    active,
    stage: payload.stage ? String(payload.stage) : "",
    steps: boundedSteps,
    delegatedTotal,
    delegatedResponded,
    source: payload.source ? String(payload.source) : "",
  };
}

function allowsSmoothMotion(browserRef, documentRef) {
  try {
    if (documentRef && documentRef.documentElement && documentRef.documentElement.dataset) {
      if (documentRef.documentElement.dataset.uiMotion === "off") {
        return false;
      }
    }
    if (browserRef && typeof browserRef.matchMedia === "function") {
      if (browserRef.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        return false;
      }
    }
  } catch {
    return false;
  }
  return true;
}

/**
 * Create the Web Chat live-progress controller.
 *
 * Responsibilities:
 * - Own the persistent live progress bubble DOM node (no data-message-id).
 * - Enforce polling gates (enabled, signed in, document visible, active thread busy).
 * - Prevent stale responses from resurrecting the bubble after busy->idle or thread switch (C05).
 * - Incrementally patch steps, update delegation counters, and auto-scroll smoothly while yielding on scroll-up.
 */
export function createLiveProgressController({
  browser = typeof window !== "undefined" ? window : globalThis,
  document: documentRef = typeof document !== "undefined" ? document : null,
  lifecycle,
  requestClient,
  storage = defaultStorage(),
  getContext,
  onVisibilityChange = () => {},
  onEnabledChange = () => {},
  onUnauthorized = () => {},
  pollIntervalMs = DEFAULT_POLL_INTERVAL_MS,
  maxBackoffMs = MAX_BACKOFF_INTERVAL_MS,
  waitElapsedRefreshMs = WAIT_ELAPSED_REFRESH_INTERVAL_MS,
  now = () => Date.now(),
}) {
  let enabled = readLiveWorkingStatusPreference(storage);
  let activeSessionKey = "";
  let lastBusy = false;
  let lastServerBusy = false;
  let serverActive = false;
  let generation = 0;
  let timerId = null;
  let waitElapsedTimerId = null;
  let activeWaitStepId = null;
  let activeWaitCreatedAt = "";
  let abortController = null;
  let inFlight = false;
  let backoffMs = pollIntervalMs;
  let visible = false;
  let followBottom = true;
  let lastObservedScrollTop = 0;
  let programmaticTargetTop = null;
  let renderedStepsById = new Map();
  let placeholderNode = null;

  const dom = buildBubbleDom(documentRef);

  function buildBubbleDom(doc) {
    if (!doc || typeof doc.createElement !== "function") {
      return null;
    }
    const root = doc.createElement("section");
    root.className = "live-progress-bubble";
    root.setAttribute("data-live-progress-bubble", "true");
    root.setAttribute("aria-label", "TeamLead live working status");

    const header = doc.createElement("div");
    header.className = "live-progress-header";
    header.setAttribute("role", "status");
    header.setAttribute("aria-live", "polite");

    const dot = doc.createElement("span");
    dot.className = "live-progress-indicator-dot";
    dot.setAttribute("aria-hidden", "true");

    const title = doc.createElement("span");
    title.className = "live-progress-title";
    title.textContent = "Working";

    const meta = doc.createElement("span");
    meta.className = "live-progress-meta";
    meta.textContent = "Live status";

    header.appendChild(dot);
    header.appendChild(title);
    header.appendChild(meta);

    const delegation = doc.createElement("div");
    delegation.className = "live-progress-delegation";
    delegation.setAttribute("data-live-progress-delegation", "true");
    delegation.setAttribute("role", "status");
    delegation.setAttribute("aria-live", "polite");
    delegation.hidden = true;

    const delegationIconWrap = doc.createElement("span");
    delegationIconWrap.className = "live-progress-delegation-icon";
    delegationIconWrap.appendChild(createSvgIcon(doc, "delegation"));

    const delegationLabel = doc.createElement("span");
    delegationLabel.className = "live-progress-delegation-label";

    const delegationCounter = doc.createElement("span");
    delegationCounter.className = "live-progress-delegation-counter";

    delegation.appendChild(delegationIconWrap);
    delegation.appendChild(delegationLabel);
    delegation.appendChild(delegationCounter);

    const viewport = doc.createElement("div");
    viewport.className = "live-progress-viewport";
    viewport.setAttribute("data-live-progress-viewport", "true");

    const stepsList = doc.createElement("ol");
    stepsList.className = "live-progress-steps";
    stepsList.setAttribute("data-live-progress-steps", "true");
    stepsList.setAttribute("aria-live", "off");
    viewport.appendChild(stepsList);

    root.appendChild(header);
    root.appendChild(delegation);
    root.appendChild(viewport);

    if (lifecycle && typeof lifecycle.listen === "function") {
      lifecycle.listen(viewport, "scroll", handleViewportScroll, { passive: true });
    } else if (typeof viewport.addEventListener === "function") {
      viewport.addEventListener("scroll", handleViewportScroll, { passive: true });
    }

    return {
      root,
      title,
      meta,
      delegation,
      delegationLabel,
      delegationCounter,
      viewport,
      stepsList,
    };
  }

  function updateTopFade() {
    if (!dom) return;
    const { viewport } = dom;
    const hasOverflow = (viewport.scrollHeight - viewport.clientHeight) > TOP_FADE_THRESHOLD_PX;
    const scrolledDown = viewport.scrollTop > TOP_FADE_THRESHOLD_PX;
    viewport.classList.toggle("has-top-fade", Boolean(hasOverflow && scrolledDown));
  }

  function handleViewportScroll() {
    if (!dom) return;
    const { viewport } = dom;
    const currentTop = viewport.scrollTop;
    const movingUp = currentTop < lastObservedScrollTop - 1;
    const distance = viewport.scrollHeight - currentTop - viewport.clientHeight;
    lastObservedScrollTop = currentTop;

    if (movingUp) {
      programmaticTargetTop = null;
      followBottom = false;
    } else if (distance <= BOTTOM_FOLLOW_THRESHOLD_PX) {
      programmaticTargetTop = null;
      followBottom = true;
    } else if (programmaticTargetTop === null) {
      followBottom = false;
    }
    updateTopFade();
  }

  function scrollViewportToBottom() {
    if (!dom || !followBottom) {
      updateTopFade();
      return;
    }
    const { viewport } = dom;
    const targetTop = Math.max(0, viewport.scrollHeight - viewport.clientHeight);
    if (typeof viewport.scrollTo === "function" && allowsSmoothMotion(browser, documentRef)) {
      programmaticTargetTop = targetTop;
      viewport.scrollTo({ top: targetTop, behavior: "smooth" });
      if (Math.abs(viewport.scrollTop - targetTop) <= 1) {
        lastObservedScrollTop = viewport.scrollTop;
        programmaticTargetTop = null;
      }
    } else {
      programmaticTargetTop = null;
      viewport.scrollTop = targetTop;
      lastObservedScrollTop = viewport.scrollTop;
    }
    updateTopFade();
  }

  function clearWaitElapsedTimer() {
    if (waitElapsedTimerId !== null) {
      if (lifecycle && typeof lifecycle.clearInterval === "function") {
        lifecycle.clearInterval(waitElapsedTimerId);
      } else if (browser && typeof browser.clearInterval === "function") {
        browser.clearInterval(waitElapsedTimerId);
      }
      waitElapsedTimerId = null;
    }
  }

  function refreshWaitElapsedDisplay() {
    if (!activeWaitStepId || !activeWaitCreatedAt) {
      return;
    }
    const entry = renderedStepsById.get(activeWaitStepId);
    if (!entry || !entry.elapsedNode) {
      return;
    }
    const formatted = formatWaitElapsed(activeWaitCreatedAt, now());
    if (formatted && entry.elapsedNode.textContent !== formatted) {
      entry.elapsedNode.textContent = formatted;
    }
  }

  function syncWaitElapsedTimer() {
    const hidden = Boolean(documentRef && documentRef.hidden);
    if (!visible || hidden || !activeWaitStepId || !activeWaitCreatedAt) {
      clearWaitElapsedTimer();
      return;
    }
    refreshWaitElapsedDisplay();
    if (waitElapsedTimerId !== null) {
      return;
    }
    const intervalFn = lifecycle && typeof lifecycle.interval === "function"
      ? (fn, ms) => lifecycle.interval(fn, ms)
      : (browser && typeof browser.setInterval === "function"
        ? (fn, ms) => browser.setInterval(fn, ms)
        : null);
    if (!intervalFn) {
      return;
    }
    waitElapsedTimerId = intervalFn(() => {
      if (!visible || (documentRef && documentRef.hidden) || !activeWaitStepId) {
        clearWaitElapsedTimer();
        return;
      }
      refreshWaitElapsedDisplay();
    }, waitElapsedRefreshMs);
  }

  function clearRenderedContent() {
    renderedStepsById = new Map();
    placeholderNode = null;
    activeWaitStepId = null;
    activeWaitCreatedAt = "";
    clearWaitElapsedTimer();
    followBottom = true;
    lastObservedScrollTop = 0;
    programmaticTargetTop = null;
    if (!dom) return;
    dom.title.textContent = "Working";
    dom.delegation.hidden = true;
    dom.delegationLabel.textContent = "";
    dom.delegationCounter.textContent = "";
    dom.delegation.removeAttribute("data-delegated-total");
    dom.delegation.removeAttribute("data-delegated-responded");
    if (typeof dom.stepsList.replaceChildren === "function") {
      dom.stepsList.replaceChildren();
    } else {
      dom.stepsList.textContent = "";
    }
    dom.viewport.scrollTop = 0;
    dom.viewport.classList.remove("has-top-fade");
  }

  function clearTimer() {
    if (timerId !== null) {
      if (lifecycle && typeof lifecycle.clearTimeout === "function") {
        lifecycle.clearTimeout(timerId);
      } else if (browser && typeof browser.clearTimeout === "function") {
        browser.clearTimeout(timerId);
      }
      timerId = null;
    }
  }

  function abortInFlight() {
    if (abortController) {
      try {
        abortController.abort();
      } catch {
        // Ignore already-aborted controllers.
      }
      abortController = null;
    }
    inFlight = false;
  }

  function cancelPendingWork() {
    clearTimer();
    abortInFlight();
  }

  function readContext() {
    const raw = typeof getContext === "function" ? (getContext() || {}) : {};
    const hidden = Boolean(documentRef && documentRef.hidden);
    return {
      authenticated: Boolean(raw.authenticated),
      sessionKey: String(raw.sessionKey || "").trim(),
      busy: Boolean(raw.busy),
      serverBusy: Boolean(raw.serverBusy),
      hidden,
    };
  }

  function canPoll(ctx) {
    return Boolean(enabled && ctx.authenticated && !ctx.hidden && ctx.busy && ctx.sessionKey);
  }

  function setVisible(nextVisible, { notify = true } = {}) {
    const normalized = Boolean(nextVisible);
    if (visible === normalized) {
      return;
    }
    visible = normalized;
    if (!visible) {
      clearWaitElapsedTimer();
    }
    if (notify) {
      onVisibilityChange(visible);
    }
  }

  function renderSnapshot(snapshot) {
    if (!dom) return;
    const delegation = formatDelegationStatus(
      snapshot.delegatedTotal,
      snapshot.delegatedResponded,
    );
    let nextTitle = "Working";
    if (delegation) {
      dom.delegation.hidden = false;
      dom.delegation.setAttribute("data-delegated-total", String(delegation.total));
      dom.delegation.setAttribute("data-delegated-responded", String(delegation.responded));
      if (dom.delegationLabel.textContent !== delegation.totalLabel) {
        dom.delegationLabel.textContent = delegation.totalLabel;
      }
      if (dom.delegationCounter.textContent !== delegation.respondedLabel) {
        dom.delegationCounter.textContent = delegation.respondedLabel;
      }
      nextTitle = delegation.responded < delegation.total
        ? "Delegating"
        : "Synthesizing";
    } else {
      dom.delegation.hidden = true;
      dom.delegation.removeAttribute("data-delegated-total");
      dom.delegation.removeAttribute("data-delegated-responded");
    }
    if (dom.title.textContent !== nextTitle) {
      dom.title.textContent = nextTitle;
    }

    const { stepsList } = dom;
    const nextWaitStepId = findActiveWaitingStepId(snapshot);
    if (!snapshot.steps.length) {
      activeWaitStepId = null;
      activeWaitCreatedAt = "";
      clearWaitElapsedTimer();
      if (renderedStepsById.size > 0) {
        renderedStepsById.clear();
        if (typeof stepsList.replaceChildren === "function") {
          stepsList.replaceChildren();
        } else {
          stepsList.textContent = "";
        }
      }
      if (!placeholderNode) {
        placeholderNode = createStepItem(documentRef, {
          id: "__placeholder__",
          kind: "thinking",
          summary: "Working on your request…",
        }, true);
        stepsList.appendChild(placeholderNode);
      }
      scrollViewportToBottom();
      return;
    }

    if (placeholderNode && placeholderNode.parentNode === stepsList) {
      stepsList.removeChild(placeholderNode);
      placeholderNode = null;
    }

    const nextIds = new Set();
    let changed = false;
    let nextWaitCreatedAt = "";

    // .live-progress-viewport uses overflow-anchor: none in styles.css so evicting
    // older steps from the top of the 30-step window does not shift scrollTop and
    // falsely cancel followBottom on the next paint's scroll event (C20, C21).
    snapshot.steps.forEach((step) => {
      nextIds.add(step.id);
      let entry = renderedStepsById.get(step.id);
      if (entry) {
        if (entry.textNode.textContent !== step.summary) {
          entry.textNode.textContent = step.summary;
          changed = true;
        }
        if (entry.kind !== step.kind) {
          entry.item.classList.remove(`is-${entry.kind}`);
          entry.item.classList.add(`is-${step.kind}`);
          entry.iconWrap.replaceChildren(createSvgIcon(documentRef, step.kind));
          entry.kind = step.kind;
          changed = true;
        }
      } else {
        entry = createStepItem(documentRef, step, false);
        renderedStepsById.set(step.id, entry);
        stepsList.appendChild(entry.item);
        changed = true;
      }
      if (step.id === nextWaitStepId) {
        const formatted = formatWaitElapsed(step.createdAt, now());
        if (formatted) {
          nextWaitCreatedAt = step.createdAt;
          if (!entry.elapsedNode) {
            const elapsedNode = documentRef.createElement("span");
            elapsedNode.className = "live-progress-step-elapsed";
            elapsedNode.setAttribute("data-live-progress-wait-elapsed", "true");
            entry.item.appendChild(elapsedNode);
            entry.elapsedNode = elapsedNode;
          }
          if (entry.elapsedNode.textContent !== formatted) {
            entry.elapsedNode.textContent = formatted;
          }
        }
      } else if (entry.elapsedNode) {
        if (entry.elapsedNode.parentNode === entry.item) {
          entry.item.removeChild(entry.elapsedNode);
        }
        entry.elapsedNode = null;
      }
    });

    for (const [id, entry] of Array.from(renderedStepsById.entries())) {
      if (!nextIds.has(id)) {
        if (entry.item.parentNode === stepsList) {
          stepsList.removeChild(entry.item);
        }
        renderedStepsById.delete(id);
        changed = true;
      }
    }

    activeWaitStepId = nextWaitCreatedAt ? nextWaitStepId : null;
    activeWaitCreatedAt = nextWaitCreatedAt;
    syncWaitElapsedTimer();

    if (changed) {
      scrollViewportToBottom();
    } else {
      updateTopFade();
    }
  }

  function createStepItem(doc, step, isPlaceholder) {
    const item = doc.createElement("li");
    item.className = `live-progress-step is-${step.kind}` + (isPlaceholder ? " is-placeholder" : "");
    item.setAttribute("data-step-id", step.id);
    item.setAttribute("data-step-kind", step.kind);

    const iconWrap = doc.createElement("span");
    iconWrap.className = "live-progress-step-icon";
    iconWrap.appendChild(createSvgIcon(doc, step.kind));

    const textNode = doc.createElement("span");
    textNode.className = "live-progress-step-text";
    textNode.textContent = step.summary;

    item.appendChild(iconWrap);
    item.appendChild(textNode);
    if (isPlaceholder) {
      return item;
    }
    return { item, iconWrap, textNode, elapsedNode: null, kind: step.kind };
  }

  function scheduleNextPoll(delayMs, expectedGen) {
    clearTimer();
    const ctx = readContext();
    if (!canPoll(ctx) || expectedGen !== generation) {
      return;
    }
    const scheduleFn = lifecycle && typeof lifecycle.timeout === "function"
      ? (fn, ms) => lifecycle.timeout(fn, ms)
      : (fn, ms) => browser.setTimeout(fn, ms);
    timerId = scheduleFn(() => {
      timerId = null;
      if (expectedGen !== generation) {
        return;
      }
      pollNow();
    }, delayMs);
  }

  async function pollNow() {
    const ctx = readContext();
    if (!canPoll(ctx) || inFlight) {
      return;
    }
    clearTimer();
    const requestGen = generation;
    const sessionKey = ctx.sessionKey;
    const Controller = browser && typeof browser.AbortController === "function"
      ? browser.AbortController
      : AbortController;
    const controller = new Controller();
    abortController = controller;
    inFlight = true;

    const url = `/api/web-chat/sessions/${encodeURIComponent(sessionKey)}/live-progress`;
    let response;
    try {
      response = await requestClient.fetch(url, {
        method: "GET",
        credentials: "same-origin",
        cache: "no-store",
        signal: controller.signal,
      });
    } catch (error) {
      if (abortController === controller) {
        abortController = null;
        inFlight = false;
      }
      if (requestGen !== generation || (error && error.name === "AbortError")) {
        return;
      }
      backoffMs = Math.min(maxBackoffMs, backoffMs * 2);
      scheduleNextPoll(backoffMs, requestGen);
      return;
    }

    if (abortController === controller) {
      abortController = null;
      inFlight = false;
    }
    // Discard stale responses after thread switch, sign-out, toggle-off, or busy->idle (C05).
    if (requestGen !== generation) {
      return;
    }

    const latestCtx = readContext();
    if (!canPoll(latestCtx) || latestCtx.sessionKey !== sessionKey) {
      return;
    }

    if (response.status === 401) {
      generation += 1;
      serverActive = false;
      clearRenderedContent();
      setVisible(false);
      onUnauthorized(response);
      return;
    }

    if (response.status === 404) {
      serverActive = false;
      clearRenderedContent();
      setVisible(false);
      backoffMs = Math.min(maxBackoffMs, backoffMs * 2);
      scheduleNextPoll(backoffMs, requestGen);
      return;
    }

    if (!response.ok) {
      backoffMs = Math.min(maxBackoffMs, backoffMs * 2);
      scheduleNextPoll(backoffMs, requestGen);
      return;
    }

    let payload;
    try {
      payload = await response.json();
    } catch {
      backoffMs = Math.min(maxBackoffMs, backoffMs * 2);
      scheduleNextPoll(backoffMs, requestGen);
      return;
    }

    if (requestGen !== generation) {
      return;
    }
    const postCtx = readContext();
    if (!canPoll(postCtx) || postCtx.sessionKey !== sessionKey) {
      return;
    }

    backoffMs = pollIntervalMs;
    const snapshot = normalizeSnapshot(payload);
    if (!snapshot || !snapshot.active) {
      serverActive = false;
      clearRenderedContent();
      setVisible(false);
      // Keep polling while thread stays busy in case the initial send hasn't recorded
      // its running request row yet; polling stops immediately once busy becomes false.
      scheduleNextPoll(pollIntervalMs, requestGen);
      return;
    }

    serverActive = true;
    const wasVisible = visible;
    renderSnapshot(snapshot);
    setVisible(true);
    syncWaitElapsedTimer();
    if (!wasVisible) {
      scrollViewportToBottom();
      if (lifecycle && typeof lifecycle.frame === "function") {
        lifecycle.frame(() => {
          if (visible) {
            scrollViewportToBottom();
          }
        });
      }
    }
    scheduleNextPoll(pollIntervalMs, requestGen);
  }

  function resetForSessionOrIdle({ notify = true } = {}) {
    generation += 1;
    cancelPendingWork();
    serverActive = false;
    backoffMs = pollIntervalMs;
    clearRenderedContent();
    setVisible(false, { notify });
  }

  function sync({ notify = true } = {}) {
    const ctx = readContext();

    if (!enabled || !ctx.authenticated) {
      if (visible || inFlight || timerId !== null || serverActive || activeSessionKey) {
        activeSessionKey = "";
        lastBusy = false;
        lastServerBusy = false;
        resetForSessionOrIdle({ notify });
      }
      return;
    }

    const sessionChanged = ctx.sessionKey !== activeSessionKey;
    const wentIdle = lastBusy && !ctx.busy;
    const serverBecameBusy = !lastServerBusy && ctx.serverBusy;

    if (sessionChanged) {
      activeSessionKey = ctx.sessionKey;
      lastBusy = ctx.busy;
      lastServerBusy = ctx.serverBusy;
      resetForSessionOrIdle({ notify });
      if (canPoll(ctx)) {
        pollNow();
      }
      return;
    }

    if (wentIdle || !ctx.busy) {
      lastBusy = false;
      lastServerBusy = ctx.serverBusy;
      if (visible || inFlight || timerId !== null || serverActive) {
        resetForSessionOrIdle({ notify });
      }
      return;
    }

    lastBusy = ctx.busy;
    lastServerBusy = ctx.serverBusy;

    if (ctx.hidden) {
      cancelPendingWork();
      clearWaitElapsedTimer();
      return;
    }
    syncWaitElapsedTimer();

    // Active, visible, enabled, busy: poll immediately if nothing is running/scheduled,
    // or if serverBusy just flipped on while we had not yet observed active=true.
    if ((!inFlight && timerId === null) || (serverBecameBusy && !serverActive && !inFlight)) {
      clearTimer();
      pollNow();
    }
  }

  function applyEnabledState(normalized) {
    if (enabled === normalized) {
      return enabled;
    }
    enabled = normalized;
    onEnabledChange(enabled);
    if (!enabled) {
      activeSessionKey = "";
      lastBusy = false;
      lastServerBusy = false;
      resetForSessionOrIdle({ notify: true });
      return enabled;
    }
    sync({ notify: true });
    return enabled;
  }

  function setEnabled(nextEnabled) {
    const normalized = writeLiveWorkingStatusPreference(nextEnabled, storage);
    return applyEnabledState(normalized);
  }

  function handleStorageChange(event) {
    if (event && event.key !== null && event.key !== undefined && event.key !== LIVE_WORKING_STATUS_STORAGE_KEY) {
      return;
    }
    applyEnabledState(readLiveWorkingStatusPreference(storage));
  }

  function stop() {
    activeSessionKey = "";
    lastBusy = false;
    lastServerBusy = false;
    resetForSessionOrIdle({ notify: true });
  }

  if (documentRef && lifecycle && typeof lifecycle.listen === "function") {
    lifecycle.listen(documentRef, "visibilitychange", () => {
      sync({ notify: true });
    });
  }
  if (browser && lifecycle && typeof lifecycle.listen === "function") {
    lifecycle.listen(browser, "storage", handleStorageChange);
  }

  return {
    isEnabled: () => enabled,
    setEnabled,
    isVisible: () => visible,
    getElement: () => (visible && dom ? dom.root : null),
    getState: () => ({
      enabled,
      visible,
      activeSessionKey,
      serverActive,
      followBottom,
      inFlight,
      backoffMs,
      generation,
    }),
    sync,
    stop,
  };
}
