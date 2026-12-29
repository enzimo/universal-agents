import React, { useEffect, useRef } from "react";
import {
  APPEARANCE_MODES,
  READING_WIDTHS,
  TEXT_SIZES,
  resolveHighContrastSwitchState,
} from "../workspace/preferences.mjs";
import { SHORTCUT_KEYS, formatShortcut } from "../workspace/shortcuts.mjs";

export function PreferencesPopover({
  open,
  prefs,
  systemHighContrast = null,
  onToggleOpen,
  onClose,
  onUpdatePrefs,
}) {
  const anchorRef = useRef(null);
  const triggerRef = useRef(null);
  const wasOpenRef = useRef(open);
  const highContrastState =
    typeof systemHighContrast === "boolean"
      ? {
          checked: Boolean(prefs.highContrast || systemHighContrast),
          disabled: systemHighContrast,
          systemForced: systemHighContrast,
          description: systemHighContrast
            ? "On because your system asks for more contrast"
            : "stronger borders and clearer ink",
        }
      : resolveHighContrastSwitchState(prefs);

  useEffect(() => {
    if (!open) return undefined;
    function handleOutsideMouseDown(event) {
      if (anchorRef.current && !anchorRef.current.contains(event.target)) {
        onClose?.();
      }
    }
    document.addEventListener("mousedown", handleOutsideMouseDown);
    return () => document.removeEventListener("mousedown", handleOutsideMouseDown);
  }, [open, onClose]);

  // F10: Restore focus to the Aa trigger when the popover closes without
  // focus having moved to another intentional target (e.g. Escape key).
  useEffect(() => {
    const wasOpen = wasOpenRef.current;
    wasOpenRef.current = open;
    if (wasOpen && !open && typeof document !== "undefined") {
      const active = document.activeElement;
      if (!active || active === document.body || active === document.documentElement) {
        triggerRef.current?.focus?.();
      }
    }
  }, [open]);

  // F22: Close the popover when keyboard focus tabs outside its anchor container.
  function handleAnchorBlur(event) {
    if (!open) return;
    const nextTarget = event.relatedTarget;
    if (nextTarget && anchorRef.current && !anchorRef.current.contains(nextTarget)) {
      onClose?.();
    }
  }

  return (
    <div className="kb-prefs-anchor" ref={anchorRef} onBlur={handleAnchorBlur}>
      <button
        ref={triggerRef}
        type="button"
        className={`kb-btn kb-btn-sm kb-prefs-trigger${open ? " is-active" : ""}`}
        aria-label="Reading preferences"
        title="Reading preferences"
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => onToggleOpen?.()}
        data-testid="prefs-trigger-btn"
      >
        <span className="kb-prefs-aa" aria-hidden="true">
          Aa
        </span>
      </button>

      {open ? (
        <div
          className="kb-prefs-popover"
          role="dialog"
          aria-label="Reading preferences"
          data-testid="prefs-popover"
        >
          <header className="kb-prefs-header">
            <strong className="kb-prefs-title">Reading preferences</strong>
            <p className="kb-prefs-sub">
              Yours only. They apply to every page, whatever its design.
            </p>
          </header>

          <div className="kb-prefs-body">
            <h3 className="kb-prefs-heading">Appearance</h3>
            <div className="kb-pref-seg" role="group" aria-label="Appearance">
              {APPEARANCE_MODES.map(item => (
                <button
                  key={item.id}
                  type="button"
                  className={`kb-pref-seg-btn${prefs.mode === item.id ? " is-on" : ""}`}
                  aria-pressed={prefs.mode === item.id}
                  onClick={() => onUpdatePrefs({ ...prefs, mode: item.id })}
                  data-testid={`pref-mode-${item.id}`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <h3 className="kb-prefs-heading">Reading width</h3>
            <div className="kb-pref-widths" role="group" aria-label="Reading width">
              {READING_WIDTHS.map(item => (
                <button
                  key={item.id}
                  type="button"
                  className={`kb-pref-width-btn${prefs.width === item.id ? " is-on" : ""}`}
                  data-width-option={item.id}
                  aria-pressed={prefs.width === item.id}
                  onClick={() => onUpdatePrefs({ ...prefs, width: item.id })}
                  data-testid={`pref-width-${item.id}`}
                >
                  <span className="kb-pref-width-preview" aria-hidden="true">
                    {item.bars.map((pct, idx) => (
                      <i key={idx} style={{ width: `${pct}%` }} />
                    ))}
                  </span>
                  <span className="kb-pref-width-label">{item.label}</span>
                </button>
              ))}
            </div>

            <h3 className="kb-prefs-heading">Text size</h3>
            <div className="kb-pref-seg" role="group" aria-label="Text size">
              {TEXT_SIZES.map(item => (
                <button
                  key={item.id}
                  type="button"
                  className={`kb-pref-seg-btn kb-pref-size-${item.id}${prefs.size === item.id ? " is-on" : ""}`}
                  aria-label={item.title}
                  aria-pressed={prefs.size === item.id}
                  onClick={() => onUpdatePrefs({ ...prefs, size: item.id })}
                  data-testid={`pref-size-${item.id}`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <h3 className="kb-prefs-heading">Show</h3>
            <div className="kb-pref-switches">
              <button
                type="button"
                role="switch"
                aria-checked={prefs.sidebar}
                className={`kb-pref-switch${prefs.sidebar ? " is-on" : ""}`}
                onClick={() => onUpdatePrefs({ ...prefs, sidebar: !prefs.sidebar })}
                data-testid="pref-toggle-sidebar"
              >
                <span className="kb-pref-switch-track" aria-hidden="true" />
                <span className="kb-pref-switch-copy">
                  <strong>Sidebar</strong>
                </span>
              </button>

              <button
                type="button"
                role="switch"
                aria-checked={prefs.rail}
                className={`kb-pref-switch${prefs.rail ? " is-on" : ""}`}
                onClick={() => onUpdatePrefs({ ...prefs, rail: !prefs.rail })}
                data-testid="pref-toggle-rail"
              >
                <span className="kb-pref-switch-track" aria-hidden="true" />
                <span className="kb-pref-switch-copy">
                  <strong>Contents &amp; margin notes</strong>
                </span>
              </button>

              <button
                type="button"
                role="switch"
                aria-checked={prefs.designs}
                className={`kb-pref-switch${prefs.designs ? " is-on" : ""}`}
                onClick={() => onUpdatePrefs({ ...prefs, designs: !prefs.designs })}
                data-testid="pref-toggle-designs"
              >
                <span className="kb-pref-switch-track" aria-hidden="true" />
                <span className="kb-pref-switch-copy">
                  <strong>Page designs</strong> — off shows every page in your own theme
                </span>
              </button>

              <button
                type="button"
                role="switch"
                aria-checked={highContrastState.checked}
                aria-disabled={highContrastState.disabled ? "true" : undefined}
                className={`kb-pref-switch${highContrastState.checked ? " is-on" : ""}${highContrastState.disabled ? " is-locked" : ""}`}
                onClick={() => {
                  if (highContrastState.disabled) return;
                  onUpdatePrefs({ ...prefs, highContrast: !prefs.highContrast });
                }}
                data-testid="pref-toggle-high-contrast"
              >
                <span className="kb-pref-switch-track" aria-hidden="true" />
                <span className="kb-pref-switch-copy">
                  <strong>High contrast</strong> — {highContrastState.description}
                </span>
              </button>

              <button
                type="button"
                role="switch"
                aria-checked={prefs.singleKeyShortcuts !== false}
                className={`kb-pref-switch${prefs.singleKeyShortcuts !== false ? " is-on" : ""}`}
                onClick={() =>
                  onUpdatePrefs({
                    ...prefs,
                    singleKeyShortcuts: prefs.singleKeyShortcuts === false,
                  })
                }
                data-testid="pref-toggle-single-key-shortcuts"
              >
                <span className="kb-pref-switch-track" aria-hidden="true" />
                <span className="kb-pref-switch-copy">
                  <strong>Single-key shortcuts</strong> — W for width, [ for sidebar, / for search and ? for the shortcut list
                </span>
              </button>
            </div>

            <p className="kb-prefs-hint">
              <kbd>W</kbd> cycles the width · <kbd>[</kbd> hides the sidebar ·{" "}
              <kbd>{formatShortcut(SHORTCUT_KEYS.ask)}</kbd> opens Ask · <kbd>?</kbd> lists every shortcut
            </p>
          </div>
        </div>
      ) : null}
    </div>
  );
}
