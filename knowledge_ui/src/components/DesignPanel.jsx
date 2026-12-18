import React, { useEffect, useRef } from "react";
import { VISUAL_LANGUAGE_REGISTRY, formatDesignYaml } from "../visual_language/index.mjs";
import { ReviewFlagList } from "./DiffBlock.jsx";

export function defaultDesignForStyle(styleId) {
  const styles = VISUAL_LANGUAGE_REGISTRY.styles;
  const key = Object.prototype.hasOwnProperty.call(styles, styleId)
    ? styleId
    : VISUAL_LANGUAGE_REGISTRY.default_style;
  const spec = styles[key];
  return {
    style: key,
    accent: spec.accent,
    cover: spec.cover,
    type: spec.type,
    layout: spec.layout,
  };
}

export function designsEqual(a, b) {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.style === b.style &&
    a.accent === b.accent &&
    a.cover === b.cover &&
    a.type === b.type &&
    a.layout === b.layout
  );
}

export function DesignPanel({
  open,
  page,
  savedDesign,
  draftDesign,
  colorMode = "light",
  readerDesignsEnabled = true,
  previewDesignsOff = false,
  readOnly = false,
  saving = false,
  errorMessage = "",
  errorCode = "",
  reviewFlags = [],
  onChangeDraft,
  onChangeColorMode,
  onTogglePreviewDesignsOff,
  onSave,
  onReset,
  onRemoveDesign,
  onConfirmReview,
  onClose,
}) {
  const closeBtnRef = useRef(null);

  // F10: Move keyboard focus into the Design panel dialog when it opens.
  useEffect(() => {
    if (open && page) {
      closeBtnRef.current?.focus?.();
    }
  }, [open, page]);

  if (!open || !page) return null;

  const { styles, accents, covers, types, layouts } = VISUAL_LANGUAGE_REGISTRY;
  const baseline = savedDesign || defaultDesignForStyle(VISUAL_LANGUAGE_REGISTRY.default_style);
  const current = draftDesign || baseline;
  const hasDraftChanges = !designsEqual(baseline, current);
  const canSave = !saving && (savedDesign === null || !designsEqual(savedDesign, current));
  const yamlPreview = formatDesignYaml(current);
  const previewOffLocked = !readerDesignsEnabled;
  const effectivePreviewOff = previewOffLocked || Boolean(previewDesignsOff);

  return (
    <aside
      className="kb-design-panel"
      role="dialog"
      aria-label="Page design"
      data-testid="design-panel"
    >
      <header className="kb-design-header">
        <div className="kb-design-header-row">
          <strong className="kb-design-title">Page design</strong>
          <button
            ref={closeBtnRef}
            type="button"
            className="kb-btn kb-btn-sm"
            onClick={onClose}
            aria-label="Close page design panel"
            data-testid="design-panel-close"
          >
            Close
          </button>
        </div>
        <p className="kb-design-sub">
          Saved with the page, so everyone sees the same design. It&apos;s five named settings,
          never free-form styling, so agents can set it too.
        </p>
      </header>

      <div className="kb-design-body">
        {errorMessage ? (
          <div className="kb-banner kb-banner-error kb-design-alert" role="alert" data-testid="design-error">
            <div>
              <div>{errorMessage}</div>
              <ReviewFlagList flags={reviewFlags} />
            </div>
            {errorCode === "review_required" ? (
              <button
                type="button"
                className="kb-btn kb-btn-danger kb-btn-sm"
                disabled={saving}
                onClick={() => (onConfirmReview ? onConfirmReview() : onSave?.({ confirmReview: true }))}
                data-testid="design-save-anyway-btn"
              >
                Save anyway
              </button>
            ) : null}
          </div>
        ) : null}

        <h3 className="kb-prefs-heading">Style</h3>
        <div className="kb-design-presets" role="group" aria-label="Page style">
          {Object.entries(styles).map(([key, spec]) => {
            const accentHex = accents[spec.accent]?.hex || "#5b5bd6";
            const isActive = current.style === key;
            return (
              <button
                key={key}
                type="button"
                className={`kb-design-preset${isActive ? " is-on" : ""}`}
                aria-pressed={isActive}
                title={`${spec.label} — light and dark`}
                onClick={() => onChangeDraft?.(defaultDesignForStyle(key))}
                data-testid={`design-style-${key}`}
              >
                <span className="kb-design-swatch-box" aria-hidden="true">
                  <span
                    className="kb-design-swatch-half"
                    style={{ background: spec.light[0], color: spec.light[1] }}
                  >
                    <i className="kb-ds-t1" style={{ background: accentHex }} />
                    <i className="kb-ds-t2" />
                    <i className="kb-ds-t3" />
                  </span>
                  <span
                    className="kb-design-swatch-half is-dark"
                    style={{ background: spec.dark[0], color: spec.dark[1] }}
                  >
                    <i className="kb-ds-t1" style={{ background: accentHex }} />
                    <i className="kb-ds-t2" />
                    <i className="kb-ds-t3" />
                  </span>
                </span>
                <span className="kb-design-preset-label">{spec.label}</span>
              </button>
            );
          })}
        </div>

        <h3 className="kb-prefs-heading">Light &amp; dark</h3>
        <div className="kb-pref-seg" role="group" aria-label="Preview light or dark">
          {[
            { id: "light", label: "Light" },
            { id: "dark", label: "Dark" },
          ].map(item => (
            <button
              key={item.id}
              type="button"
              className={`kb-pref-seg-btn${colorMode === item.id ? " is-on" : ""}`}
              aria-pressed={colorMode === item.id}
              onClick={() => onChangeColorMode?.(item.id)}
              data-testid={`design-mode-${item.id}`}
            >
              {item.label}
            </button>
          ))}
        </div>
        <p className="kb-design-note">
          Every style has both versions. Each reader sees the one that matches their own setting.
        </p>

        <h3 className="kb-prefs-heading">Accent</h3>
        <div className="kb-design-accents" role="group" aria-label="Accent color">
          {Object.entries(accents).map(([key, spec]) => {
            const isActive = current.accent === key;
            return (
              <button
                key={key}
                type="button"
                className={`kb-design-accent-dot${isActive ? " is-on" : ""}`}
                aria-label={spec.label}
                aria-pressed={isActive}
                title={spec.label}
                style={{ background: spec.hex }}
                onClick={() => onChangeDraft?.({ ...current, accent: key })}
                data-testid={`design-accent-${key}`}
              />
            );
          })}
        </div>

        <h3 className="kb-prefs-heading">Cover</h3>
        <div className="kb-pref-seg kb-pref-seg-wrap" role="group" aria-label="Page cover">
          {Object.entries(covers).map(([key, spec]) => {
            const isActive = current.cover === key;
            return (
              <button
                key={key}
                type="button"
                className={`kb-pref-seg-btn${isActive ? " is-on" : ""}`}
                aria-pressed={isActive}
                onClick={() => onChangeDraft?.({ ...current, cover: key })}
                data-testid={`design-cover-${key}`}
              >
                {spec.label}
              </button>
            );
          })}
        </div>

        <h3 className="kb-prefs-heading">Typefaces</h3>
        <div className="kb-design-types" role="group" aria-label="Typeface pairing">
          {Object.entries(types).map(([key, spec]) => {
            const isActive = current.type === key;
            return (
              <button
                key={key}
                type="button"
                className={`kb-design-type-card${isActive ? " is-on" : ""}`}
                aria-pressed={isActive}
                onClick={() => onChangeDraft?.({ ...current, type: key })}
                data-testid={`design-type-${key}`}
              >
                <span
                  className="kb-design-type-sample"
                  style={{ fontFamily: `"${spec.display}", serif`, fontWeight: spec.preview_weight }}
                  aria-hidden="true"
                >
                  Aa
                </span>
                <span className="kb-design-type-name">{spec.label}</span>
              </button>
            );
          })}
        </div>

        <h3 className="kb-prefs-heading">Page&apos;s default width</h3>
        <div className="kb-pref-seg" role="group" aria-label="Page default width">
          {Object.entries(layouts).map(([key, spec]) => {
            const isActive = current.layout === key;
            return (
              <button
                key={key}
                type="button"
                className={`kb-pref-seg-btn${isActive ? " is-on" : ""}`}
                aria-pressed={isActive}
                onClick={() => onChangeDraft?.({ ...current, layout: key })}
                data-testid={`design-layout-${key}`}
              >
                {spec.label}
              </button>
            );
          })}
        </div>
        <p className="kb-design-note">
          A reader&apos;s own width choice (Aa → Reading width) wins over this.
        </p>

        <div className="kb-design-preview-toggle">
          <button
            type="button"
            role="switch"
            aria-checked={effectivePreviewOff}
            aria-disabled={previewOffLocked ? "true" : undefined}
            className={`kb-pref-switch${effectivePreviewOff ? " is-on" : ""}${previewOffLocked ? " is-locked" : ""}`}
            onClick={() => {
              if (!previewOffLocked) onTogglePreviewDesignsOff?.();
            }}
            data-testid="design-preview-off"
          >
            <span className="kb-pref-switch-track" aria-hidden="true" />
            <span className="kb-pref-switch-copy">
              {previewOffLocked
                ? "Page designs are already turned off in your reading preferences"
                : "Preview as a reader who turned page designs off"}
            </span>
          </button>
        </div>

        <pre className="kb-design-yaml" data-testid="design-yaml-preview">
          <code>{yamlPreview}</code>
        </pre>

        <div className="kb-design-agent-tip">
          <strong>Or ask an agent:</strong> “Make this page feel like a magazine feature.” The
          agent proposes these same settings through the normal proposal review.
        </div>
      </div>

      <footer className="kb-design-footer">
        {readOnly ? (
          <p className="kb-design-note" style={{ margin: 0 }}>
            Preview only — restore the page or open the current revision to save a design.
          </p>
        ) : (
          <div className="kb-design-actions">
            <button
              type="button"
              className="kb-btn kb-btn-primary kb-btn-sm"
              disabled={!canSave}
              onClick={() => onSave?.({ confirmReview: false })}
              data-testid="design-save-btn"
            >
              {saving ? "Saving…" : "Save design"}
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              disabled={saving || !hasDraftChanges}
              onClick={() => onReset?.()}
              data-testid="design-reset-btn"
            >
              Reset
            </button>
            {savedDesign !== null ? (
              <button
                type="button"
                className="kb-btn kb-btn-sm"
                disabled={saving}
                onClick={() => onRemoveDesign?.({ confirmReview: false })}
                data-testid="design-remove-btn"
              >
                Clear
              </button>
            ) : null}
          </div>
        )}
      </footer>
    </aside>
  );
}
