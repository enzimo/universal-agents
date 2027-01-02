/**
 * Workspace keyboard shortcuts for `/knowledge`.
 *
 * Supported shortcuts:
 * - `Cmd/Ctrl+K`: toggle Quick Switcher palette
 * - `Cmd/Ctrl+J`: open or minimize the Ask window
 * - `Esc`: close the Reading Preferences popover or the narrow-screen
 *   navigation drawer, or minimize Ask
 * - `W`: cycle reading width (`page` -> `comfortable` -> `wide` -> `full`)
 * - `[`: toggle the left directory sidebar
 * - `/`: move focus to the sidebar page search
 * - `?`: show the keyboard shortcut list
 *
 * Single-key and Ask shortcuts never fire while typing inside an `<input>`,
 * `<textarea>`, `<select>`, `[contenteditable]`, or `.ProseMirror` editor.
 *
 * `WORKSPACE_SHORTCUTS` is the one list every visible shortcut hint and the
 * shortcut dialog read, so a key is never described in two places.
 */

const APPLE_PLATFORM_RE = /Mac|iPhone|iPad|iPod/;

/** Key name used in `WORKSPACE_SHORTCUTS` for Cmd on Apple devices and Ctrl elsewhere. */
export const MOD_KEY = "Mod";

/**
 * Returns true on Apple devices, where the primary modifier is Cmd. Matches
 * Web Chat's `sendModifier` detection (`chat.js`). Pass `platform` in tests.
 */
export function isApplePlatform(platform) {
  const resolved =
    platform !== undefined
      ? String(platform || "")
      : typeof navigator !== "undefined" && navigator
        ? String(navigator.platform || "")
        : "";
  return APPLE_PLATFORM_RE.test(resolved);
}

/**
 * Formats a key list such as `["Mod", "K"]` for display: `⌘K` on Apple
 * devices and `Ctrl+K` elsewhere, so a hint always names the key the person
 * actually has.
 */
export function formatShortcut(keys, platform) {
  const apple = isApplePlatform(platform);
  const parts = (Array.isArray(keys) ? keys : [keys]).map(key => {
    if (key === MOD_KEY) return apple ? "⌘" : "Ctrl";
    if (key === "Enter") return "↵";
    return String(key);
  });
  return apple ? parts.join("") : parts.join("+");
}

/** `aria-keyshortcuts` value for a key list, e.g. `Meta+S` or `Control+S`. */
export function ariaKeyShortcut(keys, platform) {
  const apple = isApplePlatform(platform);
  return (Array.isArray(keys) ? keys : [keys])
    .map(key => (key === MOD_KEY ? (apple ? "Meta" : "Control") : String(key)))
    .join("+");
}

export const SHORTCUT_KEYS = Object.freeze({
  palette: Object.freeze([MOD_KEY, "K"]),
  ask: Object.freeze([MOD_KEY, "J"]),
  save: Object.freeze([MOD_KEY, "S"]),
  askSend: Object.freeze([MOD_KEY, "Enter"]),
  search: Object.freeze(["/"]),
  width: Object.freeze(["W"]),
  sidebar: Object.freeze(["["]),
  help: Object.freeze(["?"]),
  escape: Object.freeze(["Esc"]),
});

/**
 * Every workspace shortcut, in the order the shortcut dialog lists them.
 * `singleKey` marks the ones the **Single-key shortcuts** preference turns off.
 */
export const WORKSPACE_SHORTCUTS = Object.freeze([
  Object.freeze({ id: "palette", keys: SHORTCUT_KEYS.palette, label: "Find a page or run an action (quick switcher)" }),
  Object.freeze({ id: "search", keys: SHORTCUT_KEYS.search, label: "Search the page list in the sidebar", singleKey: true }),
  Object.freeze({ id: "ask", keys: SHORTCUT_KEYS.ask, label: "Open or minimize Ask" }),
  Object.freeze({ id: "askSend", keys: SHORTCUT_KEYS.askSend, label: "Send your question in Ask" }),
  Object.freeze({ id: "save", keys: SHORTCUT_KEYS.save, label: "Save the page you are editing" }),
  Object.freeze({ id: "width", keys: SHORTCUT_KEYS.width, label: "Change the reading width", singleKey: true }),
  Object.freeze({ id: "sidebar", keys: SHORTCUT_KEYS.sidebar, label: "Show or hide the sidebar", singleKey: true }),
  Object.freeze({ id: "help", keys: SHORTCUT_KEYS.help, label: "Show this list", singleKey: true }),
  Object.freeze({ id: "escape", keys: SHORTCUT_KEYS.escape, label: "Close the open panel, menu or dialog" }),
]);

/**
 * Returns true when a keydown should save the open editor: the primary
 * modifier plus `S`, never with Alt or Shift (browser and OS shortcuts) and
 * never on key repeat.
 */
export function isSaveShortcut(event) {
  if (!event || event.defaultPrevented || event.isComposing || event.repeat) return false;
  if (!(event.metaKey || event.ctrlKey) || event.altKey || event.shiftKey) return false;
  return String(event.key || "").toLowerCase() === "s";
}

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
    shortcutsOpen = false,
    prefsOpen = false,
    navDrawerOpen = false,
    designOpen = false,
    askOpen = false,
    singleKeyShortcuts = true,
    onTogglePalette = null,
    onClosePrefs = null,
    onCloseNavDrawer = null,
    onFocusSearch = null,
    onShowShortcuts = null,
    onCloseShortcuts = null,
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

  // The quick switcher and the shortcut dialog are modal and handle their own keys.
  if (paletteOpen) {
    return null;
  }
  if (shortcutsOpen) {
    // The dialog handles Escape itself while focus is inside it (and marks the
    // event handled). This covers focus that was moved out by a click on its text.
    if (key === "Escape") {
      event.preventDefault?.();
      onCloseShortcuts?.();
      return "close-shortcuts";
    }
    return null;
  }

  const editing = isEditableTarget(event.target);

  if (key === "Escape") {
    if (prefsOpen) {
      event.preventDefault?.();
      onClosePrefs?.();
      return "close-prefs";
    }
    if (navDrawerOpen) {
      event.preventDefault?.();
      onCloseNavDrawer?.();
      return "close-nav-drawer";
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

  if (key === "/") {
    event.preventDefault?.();
    onFocusSearch?.();
    return "focus-search";
  }

  if (key === "?") {
    event.preventDefault?.();
    onShowShortcuts?.();
    return "show-shortcuts";
  }

  return null;
}
