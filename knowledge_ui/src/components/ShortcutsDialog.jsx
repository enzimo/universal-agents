import React, { useEffect, useRef } from "react";
import { WORKSPACE_SHORTCUTS, formatShortcut } from "../workspace/shortcuts.mjs";

/**
 * Modal list of every workspace keyboard shortcut, opened with `?` or the
 * top-bar button. It reads `WORKSPACE_SHORTCUTS`, the same list the visible
 * key hints use, and says which keys the **Single-key shortcuts** preference
 * has turned off so a key that does nothing is explained.
 */
export function ShortcutsDialog({ open, singleKeyShortcuts = true, onClose }) {
  const closeBtnRef = useRef(null);
  const openerRef = useRef(null);

  useEffect(() => {
    if (!open || typeof document === "undefined") return undefined;
    const active = document.activeElement;
    openerRef.current =
      active && active !== document.body && active !== document.documentElement ? active : null;
    closeBtnRef.current?.focus?.();
    return () => {
      const returnEl = openerRef.current;
      openerRef.current = null;
      if (returnEl && returnEl.isConnected && typeof returnEl.focus === "function") {
        returnEl.focus();
      }
    };
  }, [open]);

  if (!open) return null;

  return (
    <div
      className="kb-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="kb-shortcuts-title"
      data-testid="shortcuts-dialog"
      onClick={e => {
        if (e.target === e.currentTarget) onClose();
      }}
      onKeyDown={e => {
        if (e.key === "Escape") {
          e.preventDefault();
          onClose();
        } else if (e.key === "Tab") {
          // Close is the only control, so Tab stays on it instead of reaching the page behind.
          e.preventDefault();
          closeBtnRef.current?.focus?.();
        }
      }}
    >
      <div className="kb-shortcuts">
        <div className="kb-shortcuts-head">
          <h2 id="kb-shortcuts-title">Keyboard shortcuts</h2>
          <button
            ref={closeBtnRef}
            type="button"
            className="kb-btn kb-btn-sm"
            onClick={onClose}
            data-testid="shortcuts-close-btn"
          >
            Close
          </button>
        </div>
        <dl className="kb-shortcuts-list">
          {WORKSPACE_SHORTCUTS.map(item => {
            const off = item.singleKey === true && !singleKeyShortcuts;
            return (
              <div
                key={item.id}
                className={`kb-shortcuts-row${off ? " is-off" : ""}`}
                data-testid={`shortcut-row-${item.id}`}
              >
                <dt>
                  <kbd>{formatShortcut(item.keys)}</kbd>
                </dt>
                <dd>
                  {item.label}
                  {off ? " (turned off)" : ""}
                </dd>
              </div>
            );
          })}
        </dl>
        <p className="kb-brand-sub kb-shortcuts-note">
          {singleKeyShortcuts
            ? "Shortcuts without a modifier key do nothing while you type in a field or the editor."
            : "Single-key shortcuts are turned off. Turn them on again in Reading preferences."}
        </p>
      </div>
    </div>
  );
}
