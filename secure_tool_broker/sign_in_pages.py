"""Page pieces shared by every broker sign-in flow (GitHub, Google, X) and the long-lived pages.

Kept apart from ``secure_tool_broker.auth_flows`` so the X sign-in module can
use them without importing the flow registry, which imports it: the page
script that polls a sign-in's status, and the status payload that script reads.

It also holds what the pages with forms share so they behave alike
(``/auth model``, ``/upgrade``, the X sign-in and the team's X app; ui/DESIGN.md,
"Controls" and "Errors and Results"):

- ``PAGE_USABILITY_STYLE``: a visible keyboard focus ring, disabled and busy
  buttons that stay readable, destructive buttons, state chips that always
  carry words, field hints and inline feedback, a table that becomes one
  block per row on a phone, and the step and progress cues;
- ``FORM_FEEDBACK_SCRIPT``: every form shows that it is running and cannot be
  sent twice, a destructive button asks once more on the same button (Escape
  keeps things as they are), a result is given the keyboard focus so a screen
  reader reads it, a copy button says whether it copied, and a masked field
  says when Caps Lock is on;
- ``input_with_attributes``: adds a hint's id (``aria-describedby``) or a
  length rule to a field another module renders.

Both the style and the script go into a page through
``render_broker_auth_page(script=...)`` (``page_extras``), so they are part of
the page's own document in the full page and in the card view. They live here
and not in ``auth_pages.BROKER_AUTH_THEME`` so the pages that do not use them
stay as they are. Neither reads, stores or sends what a person types: their
checks run in the page, and the broker checks every submission again.
"""

from __future__ import annotations

import html
import re
from typing import Any, Mapping

from secure_tools.broker_pages import SIGN_IN_MAY_REMAIN_FIELD, SIGN_IN_STATUS_DECLINED

# How long a sign-in page (and the sign-in process behind it) stays open:
# 15 minutes, because setting up a tool can take several steps, such as
# creating a Google Cloud app before signing in (owner's decision 2026-09-29).
SIGN_IN_PAGE_SECONDS = 15 * 60

# Set in a broker page session's ``state`` when the broker rebuilt the page
# from its signed link after a restart (``SecureToolBrokerService``):
# everything the page held only in memory is gone. A flow whose page must not
# act on a rebuilt session checks it (``/upgrade``'s export page). Kept here,
# not in ``auth_flows``, for the same import reason as the rest of this module.
SESSION_RESTORED_AFTER_RESTART = "restored_after_restart"

# Show the whole address as the link text only when it is short enough to read.
AUTH_LINK_TEXT_MAX_CHARS = 100


def auth_link_html(url: str) -> str:
    """A plain link to the sign-in address under the Open button, so a person can open or copy it themselves.

    The Open button opens the address with a script, so a browser offers no
    "copy link" for it. The page script (``sign_in_wait_script``) fills this
    link in when the address arrives; until then it is hidden.
    """

    shown = "" if url else " hidden"
    text = url if len(url) <= AUTH_LINK_TEXT_MAX_CHARS else "the sign-in link"
    return (
        f'<p class="auth-link-fallback" data-broker-auth-link-row{shown}>If Open does not work, '
        f'open or copy <a data-broker-auth-link href="{html.escape(url, quote=True)}" target="_blank" '
        f'rel="noopener noreferrer">{html.escape(text)}</a>.</p>'
    )



def sign_in_wait_script() -> str:
    """Poll a sign-in page's status in place; the restart hint comes from ``data-restart-command``."""

    return """
<script>
(() => {
  const statusEl = document.getElementById("broker-auth-status");
  const authButton = document.querySelector("[data-broker-auth-open]");
  const authLink = document.querySelector("[data-broker-auth-link]");
  const authLinkRow = document.querySelector("[data-broker-auth-link-row]");
  const redirectCode = document.getElementById("google-redirect-uri");
  const deviceCode = document.getElementById("auth-code");
  const copyButton = document.getElementById("auth-code-copy");
  const restartCommand = statusEl ? statusEl.getAttribute("data-restart-command") || "" : "";
  const statusUrl = `${window.location.pathname}/status`;
  const unreachableMessage =
    "The secure broker did not answer, so this page cannot tell whether the sign-in finished. " +
    "It checks again every few seconds; keep this page open.";
  let renderedMessage = statusEl ? statusEl.getAttribute("data-markdown") || "" : "";
  let timer = null;
  let stopped = false;
  let failedChecks = 0;

  if (authButton) authButton.addEventListener("click", () => {
    const url = authButton.getAttribute("data-auth-url");
    if (!authButton.disabled && url) window.open(url, "_blank", "noopener,noreferrer");
  });

  function renderMessage(message) {
    if (!statusEl || message === renderedMessage) return;
    renderedMessage = message;
    statusEl.setAttribute("data-markdown", message);
    if (window.UABrokerRenderMarkdown) window.UABrokerRenderMarkdown(statusEl, message);
    else statusEl.textContent = message;
  }

  function stopPolling() {
    stopped = true;
    window.clearTimeout(timer);
  }

  function redirectUriFromAuthUrl(rawUrl) {
    try {
      return new URL(rawUrl).searchParams.get("redirect_uri") || "";
    } catch (_error) {
      return "";
    }
  }

  function renderAuthUrl(rawUrl) {
    if (!rawUrl || !authButton || authButton.getAttribute("data-auth-url") === rawUrl) return;
    authButton.setAttribute("data-auth-url", rawUrl);
    authButton.textContent = "Open";
    authButton.disabled = false;
    if (authLink) {
      authLink.href = rawUrl;
      authLink.textContent = rawUrl.length <= 100 ? rawUrl : "the sign-in link";
      if (authLinkRow) authLinkRow.hidden = false;
    }

    const redirectUri = redirectUriFromAuthUrl(rawUrl);
    if (redirectCode && redirectUri && redirectCode.textContent !== redirectUri) redirectCode.textContent = redirectUri;
  }

  async function pollStatus() {
    if (stopped) return;
    try {
      const response = await fetch(statusUrl, {cache: "no-store"});
      if (stopped) return;
      if (response.status === 404 || response.status === 410) {
        stopPolling();
        if (authButton) {
          authButton.disabled = true;
          authButton.textContent = "Closed";
        }
        renderMessage(`This sign-in page is no longer available. Start again with ${restartCommand}.`);
        return;
      }
      if (!response.ok) return;
      const payload = await response.json();
      if (stopped) return;
      failedChecks = 0;
      renderMessage(payload.message || "");
      if (payload.external_url) renderAuthUrl(payload.external_url);
      if (deviceCode && payload.user_code && deviceCode.textContent !== payload.user_code) {
        deviceCode.textContent = payload.user_code;
        if (copyButton) copyButton.disabled = false;
      }
      if (payload.status === "success" || payload.status === "error" || payload.status === "declined") {
        stopPolling();
        // Navigate with GET once, including when this page was rendered by a form POST. Without the
        // "#<form-id>" a form's result left in the address: going to the same address with it would
        // only scroll, and the page would keep showing the open sign-in. The query stays, so a card
        // (?view=card) stays a card.
        window.location.replace(window.location.pathname + window.location.search);
      }
    } catch (_error) {
      // One missed answer is usually a blip; say so only when the broker stays silent.
      failedChecks += 1;
      if (!stopped && failedChecks >= 2) renderMessage(unreachableMessage);
    } finally {
      // Schedule after completion so slow responses cannot overlap or arrive out of order.
      if (!stopped) timer = window.setTimeout(pollStatus, 3000);
    }
  }
  pollStatus();
})();
</script>"""


# What the pages with forms add to the broker's theme (module docstring). Every colour comes from the
# theme's own variables or from ui/DESIGN.md, so both colour modes and custom palettes keep their
# contrast: white on the danger colour is 6.5:1 in light mode (#b91c1c) and 5.1:1 in dark (#b94850).
PAGE_USABILITY_STYLE = """
<style>
  :root {
    --focus-ring: #075985;
    --warn-line: #b7791f;
    --warn-low: rgba(183, 121, 31, 0.14);
    --warn-text: #6b4100;
  }
  :root[data-color-mode="dark"] {
    --focus-ring: #62d5f3;
    --warn-line: #f0a35a;
    --warn-low: rgba(240, 163, 90, 0.16);
    --warn-text: #f6c592;
  }
  /* The theme lays buttons out itself, which would show one marked hidden (a copy button no browser can use). */
  [hidden] { display: none !important; }
  .visually-hidden {
    position: absolute;
    width: 1px;
    height: 1px;
    margin: -1px;
    padding: 0;
    overflow: hidden;
    clip-path: inset(50%);
    white-space: nowrap;
    border: 0;
  }
  /* The keyboard's place on the page is always visible, also on the reveal button and the result just shown. */
  a:focus-visible,
  button:focus-visible,
  .button:focus-visible,
  .secret-toggle:focus-visible,
  summary:focus-visible,
  input[type="checkbox"]:focus-visible,
  [tabindex="-1"]:focus-visible {
    outline: 3px solid var(--focus-ring);
    outline-offset: 2px;
  }
  button.danger-action {
    border-color: var(--danger);
    background: var(--danger);
    color: #ffffff;
  }
  button.danger-action[data-confirm-armed],
  button.secondary-action[data-confirm-armed] {
    border-color: var(--danger);
    box-shadow: 0 0 0 3px var(--danger-low);
  }
  /* Disabled and busy buttons stay outlined with readable text; never a faded accent fill (ui/DESIGN.md). */
  button:disabled {
    cursor: not-allowed;
    border-color: var(--line-strong);
    background: var(--surface-soft);
    color: var(--text-muted);
    box-shadow: none;
  }
  button[aria-busy="true"] { cursor: progress; color: var(--text-strong); }
  button[aria-busy="true"]::before,
  .progress-ring {
    content: "";
    flex: 0 0 auto;
    width: 0.9em;
    height: 0.9em;
    border: 2px solid currentColor;
    border-right-color: transparent;
    border-radius: 50%;
    animation: ua-broker-spin 0.9s linear infinite;
  }
  button[aria-busy="true"]::before { margin-right: 0.5em; }
  @keyframes ua-broker-spin { to { transform: rotate(360deg); } }
  @media (prefers-reduced-motion: reduce) {
    button[aria-busy="true"]::before,
    .progress-ring { animation: none; }
  }
  .progress-line { display: flex; align-items: flex-start; gap: 0.65rem; }
  .progress-line .progress-ring { width: 1.1rem; height: 1.1rem; margin-top: 0.2rem; color: var(--accent-high); }
  input[readonly] { border-style: dashed; color: var(--text-muted); }
  input:disabled { border-style: dashed; color: var(--text-muted); cursor: not-allowed; }
  input[aria-invalid="true"],
  textarea[aria-invalid="true"] { border-color: var(--danger); }
  .field-hint { margin: 0.35rem 0 0; max-width: 42rem; color: var(--text-muted); font-size: 0.875rem; line-height: 1.45; }
  .field-feedback { margin: 0.35rem 0 0; color: var(--text-strong); font-size: 0.875rem; font-weight: 600; }
  .field-feedback:empty { display: none; }
  .field-feedback[data-state="bad"] { color: var(--danger-text); }
  .field-feedback[data-state="warn"] { color: var(--warn-text); }
  textarea.address-input {
    min-height: 6rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    font-size: 0.875rem;
    overflow-wrap: anywhere;
  }
  /* Where to go on a long page. */
  .page-jump { display: flex; flex-wrap: wrap; gap: 0.35rem 1rem; margin-top: 1rem; font-size: 0.9375rem; font-weight: 600; }
  .page-jump-label { color: var(--text-muted); }
  .part-summary { margin-bottom: 0.75rem; color: var(--text-strong); font-weight: 600; }
  /* A state is a word in a chip; the colour only repeats what the word says. */
  .state-chip {
    display: inline-block;
    margin: 0 0.25rem 0.2rem 0;
    padding: 0.05rem 0.55rem;
    border: 1px solid var(--line-strong);
    border-radius: 999rem;
    background: var(--surface-soft);
    color: var(--text-strong);
    font-size: 0.8125rem;
    font-weight: 700;
    white-space: nowrap;
  }
  .state-chip.state-ok {
    border-color: var(--broker-chip-border);
    background: var(--broker-chip-bg);
    color: var(--broker-chip-text);
  }
  .state-chip.state-warning { border-color: var(--warn-line); background: var(--warn-low); color: var(--warn-text); }
  .state-chip.state-problem { border-color: var(--danger); background: var(--danger-low); color: var(--danger-text); }
  .state-detail { display: block; color: var(--text-muted); font-size: 0.8125rem; }
  .message-table-wrap form { display: block; margin: 0; }
  .message-table-wrap button { min-height: 2rem; padding: 0.3rem 0.75rem; font-size: 0.875rem; }
  .message-table-wrap tbody th { background: none; font-weight: 650; overflow-wrap: anywhere; }
  /* On a phone each row is its own block with the column names beside the values, instead of a sideways scroll. */
  @media (max-width: 40rem) {
    .stack-table thead { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
    .stack-table,
    .stack-table tbody,
    .stack-table tr,
    .stack-table tbody th,
    .stack-table td { display: block; width: 100%; }
    .stack-table tr { margin-bottom: 0.75rem; padding: 0.55rem 0.7rem; border: 1px solid var(--line); border-radius: 8px; }
    .message-table-wrap .stack-table tbody th,
    .message-table-wrap .stack-table td { padding: 0.2rem 0; border: 0; }
    .stack-table td[data-label]::before {
      content: attr(data-label);
      display: block;
      color: var(--text-muted);
      font-size: 0.75rem;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }
    .stack-table td:empty { display: none; }
  }
  /* The steps of a page that does one thing in order, with the current one marked. */
  .flow-steps {
    counter-reset: flow;
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem 0.5rem;
    margin: 1rem 0 0;
    padding: 0;
    list-style: none;
    font-size: 0.875rem;
  }
  .flow-steps li {
    counter-increment: flow;
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.2rem 0.7rem;
    border: 1px solid var(--line);
    border-radius: 999rem;
    color: var(--text-muted);
    font-weight: 600;
  }
  .flow-steps li::before { content: counter(flow) "."; }
  .flow-steps li[data-done]::before { content: "\\2713"; }
  .flow-steps li[aria-current="step"] {
    border-color: var(--accent-high);
    background: var(--accent-low);
    color: var(--text-strong);
  }
  .copy-row { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 0.75rem; margin-top: 0.75rem; }
  .copy-row button { min-height: 2rem; padding: 0.3rem 0.8rem; font-size: 0.875rem; }
  /* Room for a finger on touch screens; the reveal button and Decline keep their own size. */
  @media (pointer: coarse) {
    button,
    .button,
    .message-table-wrap button,
    .copy-row button { min-height: 2.75rem; }
  }
</style>
"""

# Shown on a busy button without a label of its own.
BUSY_LABEL = "Working\u2026"
# How long a destructive button waits for its second press before it goes back.
CONFIRM_SECONDS = 8

FORM_FEEDBACK_SCRIPT = (
    """
<script>
(() => {
  const main = document.querySelector("main") || document.body;
  let live = null;
  // One polite line for what a button just did; it takes no room on the page.
  function announce(text) {
    if (!live) {
      live = document.createElement("p");
      live.className = "visually-hidden";
      live.setAttribute("role", "status");
      live.setAttribute("aria-live", "polite");
      main.appendChild(live);
    }
    live.textContent = text;
  }

  // A destructive button asks once more on the same button; Escape, leaving it or waiting keeps things as they are.
  function settle(button) {
    window.clearTimeout(Number(button.dataset.confirmTimer));
    delete button.dataset.confirmArmed;
    delete button.dataset.confirmTimer;
  }
  function disarm(button) {
    if (button.dataset.confirmArmed !== "1") return false;
    settle(button);
    button.textContent = button.dataset.confirmIdleLabel || "";
    if (button.dataset.confirmIdleName) button.setAttribute("aria-label", button.dataset.confirmIdleName);
    return true;
  }
  for (const button of document.querySelectorAll("button[data-confirm-label]")) {
    button.addEventListener("click", (event) => {
      if (button.dataset.confirmArmed === "1") return;
      event.preventDefault();
      const label = button.dataset.confirmLabel;
      const name = button.getAttribute("aria-label") || "";
      button.dataset.confirmIdleLabel = button.textContent;
      if (name) {
        button.dataset.confirmIdleName = name;
        button.setAttribute("aria-label", `${label}: ${name}`);
      }
      button.textContent = label;
      button.dataset.confirmArmed = "1";
      button.dataset.confirmTimer = String(window.setTimeout(() => disarm(button), __CONFIRM_SECONDS__ * 1000));
      announce(`${label}: select the button again to go ahead, or press Escape to keep things as they are.`);
    });
    button.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && disarm(button)) announce("Nothing was changed.");
    });
    button.addEventListener("blur", () => disarm(button));
  }

  // Every form shows that it is running and cannot be sent twice, by itself or by another form's button.
  // A page's own check that stopped the submission (preventDefault) leaves the buttons ready.
  for (const form of document.querySelectorAll("form[method=post]")) {
    form.addEventListener("submit", (event) => {
      if (event.defaultPrevented) return;
      const button = event.submitter || form.querySelector("button[type=submit]");
      if (button) {
        settle(button);
        button.style.minWidth = `${Math.ceil(button.getBoundingClientRect().width)}px`;
        button.setAttribute("aria-busy", "true");
        button.textContent = button.dataset.busyLabel || "__BUSY_LABEL__";
      }
      for (const other of document.querySelectorAll("button[type=submit]")) other.disabled = true;
      const progress = form.querySelector("[data-form-progress]");
      if (progress) progress.hidden = false;
    });
  }
  // A page restored from the browser's back cache shows its buttons ready again.
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) window.location.reload();
  });

  // A form lands on itself (action="#<form-id>"), so its result is in view; the keyboard focus goes
  // to the result too, so a screen reader reads it instead of starting at the top of the page.
  let part = null;
  try {
    part = window.location.hash.length > 1 ? document.getElementById(decodeURIComponent(window.location.hash.slice(1))) : null;
  } catch (_error) {
    part = null;
  }
  const result = part
    ? part.querySelector('[role="alert"]:not([hidden]), .status[role="status"]:not([hidden])')
    : null;
  if (result) {
    result.setAttribute("tabindex", "-1");
    result.focus({preventScroll: true});
  }

  // Copy buttons appear only where the browser can copy, and say whether it did.
  for (const button of document.querySelectorAll("button[data-copy-text]")) {
    if (!navigator.clipboard || typeof navigator.clipboard.writeText !== "function") continue;
    const feedback = button.parentElement ? button.parentElement.querySelector("[data-copy-feedback]") : null;
    button.hidden = false;
    button.addEventListener("click", async () => {
      let text = "Copied.";
      try {
        await navigator.clipboard.writeText(button.dataset.copyText || "");
      } catch (_error) {
        text = "This browser did not allow the copy. Select the text and copy it yourself.";
      }
      if (feedback) feedback.textContent = text;
    });
  }

  // A masked field says when Caps Lock is on, since the typed letters cannot be seen.
  // (The selector is written without quotes so a page without a masked field never contains the
  // text of one; tests look for that text to prove a page asks for no secret.)
  for (const input of document.querySelectorAll("input[type=password]")) {
    const hint = document.createElement("p");
    hint.className = "field-feedback";
    hint.dataset.state = "warn";
    hint.setAttribute("role", "status");
    (input.closest(".secret-input-row") || input).insertAdjacentElement("afterend", hint);
    const check = (event) => {
      if (typeof event.getModifierState !== "function") return;
      const text = event.getModifierState("CapsLock") ? "Caps Lock is on." : "";
      if (hint.textContent !== text) hint.textContent = text;
    };
    input.addEventListener("keydown", check);
    input.addEventListener("keyup", check);
    input.addEventListener("blur", () => { hint.textContent = ""; });
  }
})();
</script>
""".replace("__CONFIRM_SECONDS__", str(CONFIRM_SECONDS)).replace("__BUSY_LABEL__", BUSY_LABEL)
)


def page_extras(*page_scripts: str) -> str:
    """The ``script`` of a page with forms: the shared style, the page's own scripts, then the shared script.

    The page's own scripts come first because a form's ``submit`` listeners run
    in the order they were added: a page's check that stops a submission must
    run before the shared script marks the form as busy.
    """

    return PAGE_USABILITY_STYLE + "".join(page_scripts) + FORM_FEEDBACK_SCRIPT


_FIRST_INPUT_TAG = re.compile(r"<input\b")
_ATTRIBUTE_NAME = re.compile(r"[a-z][a-z0-9-]*")


def input_with_attributes(field_html: str, attributes: Mapping[str, str]) -> str:
    """``field_html`` with ``attributes`` added to its first ``<input>``, each value escaped.

    For a field another module renders (``auth_pages.render_credential_input``)
    that needs a hint's id or a length rule. The names are this code's own
    constants; a name that is not a plain attribute name, or HTML without an
    input, is a programming mistake and raises.
    """

    for name in attributes:
        if not _ATTRIBUTE_NAME.fullmatch(name):
            raise ValueError(f"Not an attribute name: {name!r}")
    extra = "".join(f' {name}="{html.escape(str(value), quote=True)}"' for name, value in attributes.items())
    changed, count = _FIRST_INPUT_TAG.subn(lambda match: match.group(0) + extra, field_html, count=1)
    if count != 1:
        raise ValueError("The field has no input to add attributes to.")
    return changed


def count_words(count: int, singular: str, plural: str | None = None) -> str:
    """``1 endpoint`` or ``3 endpoints``: a count with its noun, so pages never write ``endpoint(s)``."""

    return f"{count} {singular if count == 1 else (plural or singular + 's')}"


def session_status_payload(session: Any) -> dict[str, Any]:
    """What a sign-in page's status route reports (the gateway's watchers and the page's own script read it).

    A page whose Decline is still stopping its sign-in process (its one-time
    claim is held) reads as pending: the Decline has not yet decided whether a
    sign-in may remain (``page_decline``), and a watcher stops at the first
    final status it reads.
    """

    status = str(session.state.get("status") or "pending")
    if status == SIGN_IN_STATUS_DECLINED and getattr(session, "submission_in_progress", False):
        status = "pending"
    message = (
        str(session.state.get("error") or session.state.get("message") or "")
        if status == "error"
        else str(session.state.get("message") or session.state.get("error") or "")
    )
    return {
        "provider": session.provider,
        "method": session.method,
        "status": status,
        "message": message,
        "external_url": session.state.get("external_url"),
        "user_code": session.state.get("user_code"),
        "exit_code": session.state.get("exit_code"),
        "diagnostic_reference": session.state.get("diagnostic_reference"),
        "failure_reason": session.state.get("failure_reason"),
        "auth_stage": session.state.get("auth_stage"),
        # The account a finished sign-in used, when the flow knows it (X); no secret.
        "username": session.state.get("username"),
        SIGN_IN_MAY_REMAIN_FIELD: bool(session.state.get(SIGN_IN_MAY_REMAIN_FIELD)),
        "expires_at": session.expires_at.isoformat(),
    }


__all__ = [
    "BUSY_LABEL",
    "CONFIRM_SECONDS",
    "FORM_FEEDBACK_SCRIPT",
    "PAGE_USABILITY_STYLE",
    "count_words",
    "input_with_attributes",
    "page_extras",
    "session_status_payload",
    "sign_in_wait_script",
]
