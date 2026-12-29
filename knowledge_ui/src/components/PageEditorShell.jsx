import React, { useEffect, useMemo, useRef, useState } from "react";
import { spaceLabel, titleFromSlug } from "../workspace/preferences.mjs";
import { SHORTCUT_KEYS, ariaKeyShortcut, formatShortcut, isSaveShortcut } from "../workspace/shortcuts.mjs";
import { TEXT, computeProposalFieldChanges, formatRefusalMessage } from "../workspace/proposals.mjs";
import { DiffBlock, ReviewFlagList } from "./DiffBlock.jsx";

// Local error code for the one check the editor makes itself before calling the gateway.
const MISSING_TITLE_CODE = "missing_title";

export function PageEditorShell({
  mode, // "edit" | "create"
  space,
  theme = "light",
  initialPage, // existing page object (edit) or { slug, title } (create)
  apiClient,
  VisualEditorComponent = null,
  onDirtyChange = null,
  onSaved,
  onCancel,
}) {
  const isCreate = mode === "create";
  const isHomeCreate = isCreate && initialPage?.slug === "home";

  const initialSnapshot = useMemo(
    () => ({
      title: isCreate
        ? initialPage?.title || titleFromSlug(initialPage?.slug || "")
        : initialPage?.title || "",
      slug: isCreate ? initialPage?.slug || "" : initialPage?.page || "",
      summary: isCreate ? "" : initialPage?.summary || "",
      topicPath: isCreate ? "" : initialPage?.topic_path || "",
      tagsText: !isCreate && Array.isArray(initialPage?.tags) ? initialPage.tags.join(", ") : "",
      body: initialPage?.body || "",
    }),
    [isCreate, initialPage],
  );

  const [title, setTitle] = useState(initialSnapshot.title);
  const [slug, setSlug] = useState(initialSnapshot.slug);
  const [summary, setSummary] = useState(initialSnapshot.summary);
  const [topicPath, setTopicPath] = useState(initialSnapshot.topicPath);
  const [tagsText, setTagsText] = useState(initialSnapshot.tagsText);
  const [body, setBody] = useState(initialSnapshot.body);
  const [editorVisualDirty, setEditorVisualDirty] = useState(false);
  const [baseRevision, setBaseRevision] = useState(isCreate ? 0 : Number(initialPage?.revision || 0));

  const [busy, setBusy] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [errorCode, setErrorCode] = useState("");
  const [flags, setFlags] = useState([]);
  const [latestPage, setLatestPage] = useState(null);
  const [loadingLatest, setLoadingLatest] = useState(false);

  const editorFlushRef = useRef(null);
  const mountedRef = useRef(true);
  const titleInputRef = useRef(null);
  const alertRef = useRef(null);
  const saveShortcutRef = useRef(null);

  useEffect(() => {
    mountedRef.current = true;
    // A new page starts with the cursor in Title, the one required field. This runs once:
    // the shell is remounted (by its `key`) whenever the page or mode changes.
    if (isCreate && !isHomeCreate) titleInputRef.current?.focus?.();
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Cmd/Ctrl+S saves from anywhere on the page while the editor is open, in
  // place of the browser's own "save this web page" dialog.
  useEffect(() => {
    function onKeyDown(event) {
      if (!isSaveShortcut(event)) return;
      event.preventDefault();
      saveShortcutRef.current?.();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const isDirty =
    title !== initialSnapshot.title ||
    slug !== initialSnapshot.slug ||
    summary !== initialSnapshot.summary ||
    topicPath !== initialSnapshot.topicPath ||
    tagsText !== initialSnapshot.tagsText ||
    body !== initialSnapshot.body ||
    editorVisualDirty;

  useEffect(() => {
    onDirtyChange?.(isDirty);
    return () => onDirtyChange?.(false);
  }, [isDirty, onDirtyChange]);

  useEffect(() => {
    setErrorMessage("");
    setErrorCode("");
    setFlags([]);
    setLatestPage(null);
    setEditorVisualDirty(false);
  }, [mode, space, initialPage?.page, initialPage?.slug]);

  // A failure shows at the top of the editor; bring it into view when the
  // person saved from further down a long page.
  useEffect(() => {
    if (errorMessage) alertRef.current?.scrollIntoView?.({ block: "center" });
  }, [errorMessage, errorCode]);

  async function loadLatestForConflict() {
    if (isCreate || !initialPage?.page) return;
    setLoadingLatest(true);
    try {
      const res = await apiClient.readPage(space, initialPage.page);
      if (!mountedRef.current) return;
      if (res?.page) {
        setLatestPage(res.page);
      }
    } catch (err) {
      if (!mountedRef.current) return;
      setErrorMessage(formatRefusalMessage(err, "Could not load the latest version."));
    } finally {
      if (mountedRef.current) setLoadingLatest(false);
    }
  }

  async function submitSave({
    confirmReview = false,
    overrideBody = null,
    overrideBaseRevision = null,
  } = {}) {
    const trimmedTitle = title.trim();
    if (!trimmedTitle) {
      setErrorMessage("The page was not saved because it has no title. Enter a title, then save again.");
      setErrorCode(MISSING_TITLE_CODE);
      titleInputRef.current?.focus?.();
      return;
    }

    let finalBody = overrideBody !== null ? overrideBody : body;
    if (overrideBody === null && typeof editorFlushRef.current === "function") {
      const flushed = editorFlushRef.current();
      if (!flushed?.ok) {
        setErrorMessage(flushed?.error || "Could not convert the editor contents to Markdown.");
        setErrorCode("serialization_error");
        return;
      }
      finalBody = flushed.markdown;
    }

    const tags = tagsText
      .split(",")
      .map(s => s.trim())
      .filter(Boolean);
    const effectiveBaseRevision =
      overrideBaseRevision !== null ? Number(overrideBaseRevision) : baseRevision;

    setBusy(true);
    setErrorMessage("");
    setErrorCode("");
    setFlags([]);

    try {
      let res;
      if (isCreate) {
        const payload = {
          title: trimmedTitle,
          summary: summary.trim(),
          topic_path: topicPath.trim(),
          tags,
          body: finalBody,
          confirm_review: confirmReview,
        };
        if (slug.trim()) payload.page = slug.trim();
        res = await apiClient.createPage(space, payload);
      } else {
        res = await apiClient.savePage(space, initialPage.page, {
          title: trimmedTitle,
          summary: summary.trim(),
          topic_path: topicPath.trim(),
          tags,
          body: finalBody,
          base_revision: effectiveBaseRevision,
          confirm_review: confirmReview,
        });
      }
      if (res?.page) {
        if (!mountedRef.current) {
          onSaved?.(res.page, { detached: true });
          return;
        }
        setEditorVisualDirty(false);
        onDirtyChange?.(false);
        onSaved?.(res.page, { detached: false });
      }
    } catch (err) {
      if (!mountedRef.current) return;
      const code = String(err?.code || "");
      const payloadFlags = err?.payload?.review_flags || err?.payload?.sensitive_flags || [];
      setErrorCode(code);
      setErrorMessage(formatRefusalMessage(err, "The page was not saved."));
      setFlags(Array.isArray(payloadFlags) ? payloadFlags : []);
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  }

  function handleCancelClick() {
    if (isDirty && typeof window.confirm === "function") {
      if (!window.confirm("You have unsaved changes. Discard your draft?")) {
        return;
      }
    }
    setEditorVisualDirty(false);
    onDirtyChange?.(false);
    onCancel?.();
  }

  saveShortcutRef.current = busy ? null : () => submitSave({ confirmReview: false });
  const saveStateLabel = busy
    ? ""
    : isDirty
      ? "Unsaved changes"
      : isCreate
        ? ""
        : "No changes yet";

  return (
    <section data-testid="page-editor">
      <div className="kb-article-title-row kb-editor-actions-bar">
        <h1 className="kb-article-title" style={{ fontSize: "1.6rem" }}>
          {isCreate ? `New ${spaceLabel(space)} page` : `Edit: ${initialPage?.title || initialPage?.page}`}
        </h1>
        <div className="kb-editor-actions">
          <span
            className={`kb-editor-save-state${isDirty ? " is-dirty" : ""}`}
            role="status"
            data-testid="editor-save-state"
          >
            {saveStateLabel}
          </span>
          <button
            type="button"
            className="kb-btn kb-btn-primary kb-btn-sm"
            disabled={busy}
            aria-busy={busy ? "true" : undefined}
            aria-keyshortcuts={ariaKeyShortcut(SHORTCUT_KEYS.save)}
            onClick={() => submitSave({ confirmReview: false })}
            data-testid="save-page-btn"
          >
            {busy ? "Saving…" : isCreate ? "Create page" : "Save"}
            {busy ? null : (
              <kbd className="kb-btn-key" aria-hidden="true">
                {formatShortcut(SHORTCUT_KEYS.save)}
              </kbd>
            )}
          </button>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            disabled={busy}
            onClick={handleCancelClick}
          >
            Cancel
          </button>
        </div>
      </div>

      {errorMessage ? (
        <div ref={alertRef} className="kb-banner kb-banner-error" role="alert" data-testid="editor-alert">
          <div style={{ flex: "1 1 auto" }}>
            <div>{errorMessage}</div>
            <ReviewFlagList flags={flags} />
          </div>
          {errorCode === "review_required" ? (
            <button
              type="button"
              className="kb-btn kb-btn-danger kb-btn-sm"
              disabled={busy}
              onClick={() => submitSave({ confirmReview: true })}
              data-testid="save-anyway-btn"
            >
              Save anyway
            </button>
          ) : null}
          {errorCode === "conflict" ? (
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              disabled={loadingLatest}
              onClick={loadLatestForConflict}
              data-testid="show-latest-btn"
            >
              {loadingLatest ? "Loading latest…" : "Show the latest version"}
            </button>
          ) : null}
        </div>
      ) : null}

      {latestPage ? (() => {
        const conflictFieldChanges = computeProposalFieldChanges(latestPage, {
          title: title.trim(),
          topic_path: topicPath.trim(),
          summary: summary.trim(),
          tags: tagsText
            .split(",")
            .map(s => s.trim())
            .filter(Boolean),
        });
        return (
          <div className="kb-card" data-testid="conflict-diff-box">
            <div className="kb-article-title-row" style={{ marginBottom: 8 }}>
              <strong>
                Latest saved version (r{latestPage.revision}) vs. your draft
              </strong>
              <button
                type="button"
                className="kb-btn kb-btn-primary kb-btn-sm"
                disabled={busy}
                onClick={() => {
                  const nextBase = Number(latestPage.revision || baseRevision);
                  setBaseRevision(nextBase);
                  setLatestPage(null);
                  submitSave({ confirmReview: false, overrideBaseRevision: nextBase });
                }}
                data-testid="save-over-latest-btn"
              >
                {busy ? "Saving…" : `Save my draft over r${latestPage.revision}`}
              </button>
            </div>
            <p className="kb-brand-sub" style={{ margin: "0 0 8px" }}>
              {TEXT.LATEST_SHOWN}
            </p>
            {conflictFieldChanges.length > 0 ? (
              <div style={{ marginBottom: 10 }} data-testid="conflict-field-changes">
                <strong style={{ fontSize: "0.9rem" }}>Details that differ</strong>
                <dl style={{ margin: "6px 0 0" }}>
                  {conflictFieldChanges.map(fc => (
                    <div key={fc.label} style={{ marginBottom: 4 }}>
                      <dt style={{ fontWeight: 600, fontSize: "0.86rem" }}>{fc.label}</dt>
                      <dd style={{ margin: "2px 0 0 12px", fontSize: "0.88rem" }}>
                        {(fc.before || "(none)") + " → " + (fc.after || "(none)")}
                      </dd>
                    </div>
                  ))}
                </dl>
              </div>
            ) : null}
            <DiffBlock
              before={latestPage.body || ""}
              after={body}
              emptyLabel="Your draft matches the latest saved body."
            />
          </div>
        );
      })() : null}

      <div className="kb-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <label>
          <span className="kb-brand-sub">Title</span>
          <input
            ref={titleInputRef}
            type="text"
            className="kb-input"
            value={title}
            aria-required="true"
            aria-invalid={errorCode === MISSING_TITLE_CODE ? "true" : undefined}
            readOnly={isHomeCreate}
            onChange={e => {
              setTitle(e.target.value);
              if (errorCode === MISSING_TITLE_CODE) {
                setErrorMessage("");
                setErrorCode("");
              }
            }}
            placeholder="Page title"
            data-testid="editor-title-input"
          />
        </label>

        {isCreate && !isHomeCreate ? (
          <label>
            <span className="kb-brand-sub">Page name (optional slug, e.g. rollback-plan)</span>
            <input
              type="text"
              className="kb-input"
              value={slug}
              onChange={e => setSlug(e.target.value)}
              placeholder="Derived from title if left empty"
              data-testid="editor-slug-input"
            />
          </label>
        ) : null}

        <div className="kb-editor-meta-grid">
          <label>
            <span className="kb-brand-sub">Summary</span>
            <input
              type="text"
              className="kb-input"
              value={summary}
              onChange={e => setSummary(e.target.value)}
              placeholder="One-sentence summary"
              data-testid="editor-summary-input"
            />
          </label>
          <label>
            <span className="kb-brand-sub">Tags (comma-separated)</span>
            <input
              type="text"
              className="kb-input"
              value={tagsText}
              onChange={e => setTagsText(e.target.value)}
              placeholder="release, runbook"
              data-testid="editor-tags-input"
            />
          </label>
        </div>
        <label>
          <span className="kb-brand-sub">Topic path (optional, e.g. {space === "personal" ? "personal/travel" : "team/engineering/deployments"})</span>
          <input
            type="text"
            className="kb-input"
            value={topicPath}
            onChange={e => setTopicPath(e.target.value)}
            placeholder={space === "personal" ? "personal/topic" : "team/domain/topic"}
            data-testid="editor-topic-input"
          />
        </label>
      </div>

      {VisualEditorComponent ? (
        <VisualEditorComponent
          markdown={body}
          space={space}
          theme={theme}
          apiClient={apiClient}
          onChangeMarkdown={setBody}
          onVisualDirtyChange={setEditorVisualDirty}
          flushRef={editorFlushRef}
        />
      ) : (
        <div className="kb-card">
          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
            <span className="kb-brand-sub">Markdown source</span>
          </div>
          <textarea
            className="kb-textarea"
            aria-label="Page Markdown"
            value={body}
            onChange={e => setBody(e.target.value)}
            data-testid="raw-markdown-textarea"
          />
        </div>
      )}
    </section>
  );
}
