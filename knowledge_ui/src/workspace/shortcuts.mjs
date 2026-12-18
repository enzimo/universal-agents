/**
 * Workspace keyboard shortcuts for `/knowledge`.
 *
 * Supported shortcuts:
 * - `Cmd/Ctrl+K`: toggle Quick Switcher palette
 * - `Cmd/Ctrl+J`: open or minimize the Ask window
 * - `Esc`: close the Reading Preferences popover, or minimize Ask
 * - `W`: cycle reading width (`page` -> `comfortable` -> `wide` -> `full`)
 * - `[`: toggle the left directory sidebar
 *
 * Single-key and Ask shortcuts never fire while typing inside an `<input>`,
 * `<textarea>`, `<select>`, `[contenteditable]`, or `.ProseMirror` editor.
 */

const EDITABLE_SELECTOR =
  'input, textarea, select, [contenteditable="true"], [contenteditable=""], [contenteditable="plaintext-only"], .ProseMirror';

function asElement(target) {
  if (!target || typeof target !== "object") return null;
  if (target.nodeType === 1) return target;
  if (target.parentElement && target.parentElement.nodeType === 1) {
    return target.parentElement;
  }
  return null;
}

export function isEditableTarget(target) {
  const el = asElement(target);
  if (!el) return false;
  if (el.isContentEditable === true) return true;
  const tag = String(el.tagName || "").toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
    return true;
  }
  if (typeof el.closest === "function") {
    if (el.closest(EDITABLE_SELECTOR)) return true;
  }
  let node = el.parentElement;
  while (node) {
    if (node.isContentEditable === true) return true;
    const nodeTag = String(node.tagName || "").toUpperCase();
    if (nodeTag === "INPUT" || nodeTag === "TEXTAREA" || nodeTag === "SELECT") {
      return true;
    }
    const ce = typeof node.getAttribute === "function" ? node.getAttribute("contenteditable") : null;
    if (ce === "" || ce === "true" || ce === "plaintext-only") {
      return true;
    }
    if (node.classList?.contains?.("ProseMirror")) {
      return true;
    }
    node = node.parentElement;
  }
  return false;
}

function isInsideAskWindow(target) {
  const el = asElement(target);
  if (!el) return false;
  if (typeof el.closest === "function") {
    return Boolean(el.closest("[data-ask-window]"));
  }
  let node = el;
  while (node) {
    if (typeof node.hasAttribute === "function" && node.hasAttribute("data-ask-window")) {
      return true;
    }
    node = node.parentElement;
  }
  return false;
}

/**
 * Process a `keydown` event for workspace shortcuts.
 * Returns the action name that ran, or `null` when ignored.
 */
export function handleWorkspaceKeydown(
  event,
  {
    paletteOpen = false,
    prefsOpen = false,
    designOpen = false,
    askOpen = false,
    singleKeyShortcuts = true,
    onTogglePalette = null,
    onClosePrefs = null,
    onCloseDesign = null,
    onToggleAsk = null,
    onMinimizeAsk = null,
    onCycleWidth = null,
    onToggleSidebar = null,
  } = {},
) {
  if (!event || event.defaultPrevented || event.isComposing) {
    return null;
  }

  const key = String(event.key || "");
  const lower = key.toLowerCase();
  const hasPrimaryMod = Boolean(event.metaKey || event.ctrlKey);

  if (hasPrimaryMod && !event.altKey && lower === "k") {
    event.preventDefault?.();
    onTogglePalette?.();
    return "toggle-palette";
  }

  if (paletteOpen) {
    return null;
  }

  const editing = isEditableTarget(event.target);

  if (key === "Escape") {
    if (prefsOpen) {
      event.preventDefault?.();
      onClosePrefs?.();
      return "close-prefs";
    }
    if (askOpen && isInsideAskWindow(event.target)) {
      event.preventDefault?.();
      onMinimizeAsk?.();
      return "minimize-ask";
    }
    if (designOpen && !editing) {
      event.preventDefault?.();
      onCloseDesign?.();
      return "close-design";
    }
    if (askOpen && !editing) {
      event.preventDefault?.();
      onMinimizeAsk?.();
      return "minimize-ask";
    }
    return null;
  }

  if (editing) {
    return null;
  }

  if (hasPrimaryMod && !event.altKey && lower === "j") {
    event.preventDefault?.();
    onToggleAsk?.();
    return "toggle-ask";
  }

  if (hasPrimaryMod || event.altKey) {
    return null;
  }

  if (!singleKeyShortcuts || prefsOpen || designOpen) {
    return null;
  }

  if (lower === "w") {
    event.preventDefault?.();
    onCycleWidth?.();
    return "cycle-width";
  }

  if (key === "[") {
    event.preventDefault?.();
    onToggleSidebar?.();
    return "toggle-sidebar";
  }

  return null;
}
