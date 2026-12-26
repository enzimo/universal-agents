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
