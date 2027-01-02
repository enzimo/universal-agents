/**
 * Returns true when the workspace may programmatically move focus without
 * interrupting the person: focus is unset, on body/root, disconnected, or still
 * inside one of the allowed originating/interim controls.
 */
export function canMoveFocusFrom(allowedElements = []) {
  if (typeof document === "undefined") return false;
  const active = document.activeElement;
  if (!active || active === document.body || active === document.documentElement) {
    return true;
  }
  if (!active.isConnected) {
    return true;
  }
  return allowedElements.some(el => Boolean(el) && (active === el || el.contains?.(active)));
}

/**
 * Props for a two-step confirmation button (for example "Archive", then
 * "Confirm archive"). While the button is armed, moving focus away or pressing
 * Escape disarms it, so a stray click later cannot run the destructive action.
 */
export function disarmOnLeave(armed, disarm) {
  if (!armed) return {};
  return {
    onBlur: () => disarm(),
    onKeyDown: event => {
      if (event.key !== "Escape") return;
      // Escape is used up here: it must not also minimize Ask or close a panel.
      event.preventDefault();
      disarm();
    },
  };
}
