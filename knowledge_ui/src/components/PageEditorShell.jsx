import React, { useEffect, useState } from "react";
import { formatFailureMessage } from "../api/session.mjs";
import { titleFromSlug } from "../workspace/preferences.mjs";
import { DiffBlock, ReviewFlagList } from "./DiffBlock.jsx";

export function PageEditorShell({
  mode, // "edit" | "create"
  space,
  initialPage, // existing page object (edit) or { slug, title } (create)
  apiClient,
  VisualEditorComponent = null,
  onSaved,
  onCancel,
}) {
  const isCreate = mode === "create";
  const isHomeCreate = isCreate && initialPage?.slug === "home";

  const [title, setTitle] = useState(
    isCreate ? initialPage?.title || titleFromSlug(initialPage?.slug || "") : initialPage?.title || "",
  );
  const [slug, setSlug] = useState(isCreate ? initialPage?.slug || "" : initialPage?.page || "");
  const [summary, setSummary] = useState(isCreate ? "" : initialPage?.summary || "");
  const [tagsText, setTagsText] = useState(
    !isCreate && Array.isArray(initialPage?.tags) ? initialPage.tags.join(", ") : "",
  );
  const [body, setBody] = useState(isCreate ? initialPage?.body || "" : initialPage?.body || "");
  const [baseRevision, setBaseRevision] = useState(isCreate ? 0 : Number(initialPage?.revision || 0));

  const [busy, setBusy] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [errorCode, setErrorCode] = useState("");
  const [flags, setFlags] = useState([]);
  const [latestPage, setLatestPage] = useState(null);
  const [loadingLatest, setLoadingLatest] = useState(false);

  useEffect(() => {
    setErrorMessage("");
    setErrorCode("");
    setFlags([]);
    setLatestPage(null);
  }, [mode, space, initialPage?.page, initialPage?.slug]);

  async function loadLatestForConflict() {
    if (isCreate || !initialPage?.page) return;
    setLoadingLatest(true);
    try {
      const res = await apiClient.readPage(space, initialPage.page);
      if (res?.page) {
        setLatestPage(res.page);
      }
    } catch (err) {
      setErrorMessage(formatFailureMessage(err, "Could not load the latest version."));
    } finally {
      setLoadingLatest(false);
    }
  }

  async function submitSave({ confirmReview = false, overrideBody = null } = {}) {
    const trimmedTitle = title.trim();
    if (!trimmedTitle) {
      setErrorMessage("Enter a title before saving.");
      setErrorCode("invalid_request");
      return;
    }

    const finalBody = overrideBody !== null ? overrideBody : body;
    const tags = tagsText
      .split(",")
      .map(s => s.trim())
      .filter(Boolean);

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
          tags,
          body: finalBody,
          base_revision: baseRevision,
          confirm_review: confirmReview,
        });
      }
      if (res?.page) {
        onSaved?.(res.page);
      }
    } catch (err) {
      const code = String(err?.code || "");
      const payloadFlags = err?.payload?.review_flags || err?.payload?.sensitive_flags || [];
      setErrorCode(code);
      setErrorMessage(formatFailureMessage(err, "The page was not saved."));
      setFlags(Array.isArray(payloadFlags) ? payloadFlags : []);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section data-testid="page-editor">
      <div className="kb-article-title-row" style={{ marginBottom: 14 }}>
        <h1 className="kb-article-title" style={{ fontSize: "1.6rem" }}>
          {isCreate ? `New ${space} page` : `Edit: ${initialPage?.title || initialPage?.page}`}
        </h1>
        <div style={{ display: "flex", gap: 8 }}>
          <button
            type="button"
            className="kb-btn kb-btn-primary kb-btn-sm"
            disabled={busy}
            onClick={() => submitSave({ confirmReview: false })}
            data-testid="save-page-btn"
          >
            {busy ? "Saving…" : isCreate ? "Create page" : "Save"}
          </button>
          <button type="button" className="kb-btn kb-btn-sm" disabled={busy} onClick={onCancel}>
            Cancel
          </button>
        </div>
      </div>

      {errorMessage ? (
        <div className="kb-banner kb-banner-error" role="alert" data-testid="editor-alert">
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
              {loadingLatest ? "Loading latest…" : "Show latest version"}
            </button>
          ) : null}
        </div>
      ) : null}

      {latestPage ? (
        <div className="kb-card" data-testid="conflict-diff-box">
          <div className="kb-article-title-row" style={{ marginBottom: 8 }}>
            <strong>
              Latest saved version (r{latestPage.revision}) vs. your draft
            </strong>
            <button
              type="button"
              className="kb-btn kb-btn-primary kb-btn-sm"
              onClick={() => {
                setBaseRevision(Number(latestPage.revision || baseRevision));
                setLatestPage(null);
                setErrorMessage("");
                setErrorCode("");
              }}
            >
              Save my draft over r{latestPage.revision}
            </button>
          </div>
          <DiffBlock
            before={latestPage.body || ""}
            after={body}
            emptyLabel="Your draft matches the latest saved body."
          />
        </div>
      ) : null}

      <div className="kb-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <label>
          <span className="kb-brand-sub">Title</span>
          <input
            type="text"
            className="kb-input"
            value={title}
            readOnly={isHomeCreate}
            onChange={e => setTitle(e.target.value)}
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

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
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
      </div>

      {VisualEditorComponent ? (
        <VisualEditorComponent
          markdown={body}
          space={space}
          apiClient={apiClient}
          onChangeMarkdown={setBody}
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
