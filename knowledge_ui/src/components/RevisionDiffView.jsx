import React, { useEffect, useState } from "react";
import { isSavedAskPage } from "../visual_language/index.mjs";
import { formatEditorName, formatLocalTime } from "../workspace/preferences.mjs";
import { formatFailureMessage } from "../api/session.mjs";
import { disarmOnLeave } from "../workspace/focus.mjs";
import { DiffBlock } from "./DiffBlock.jsx";

export function RevisionDiffView({
  page,
  apiClient,
  onClose,
  onOpenRevision,
  onRevert,
  actionBusy,
}) {
  const isPageHistorical =
    Number(page.shown_revision || 0) > 0 && Number(page.shown_revision) !== Number(page.revision);
  const isSavedAsk = isSavedAskPage(page);

  const [revisions, setRevisions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selectedRev, setSelectedRev] = useState(null);
  const [selectedBody, setSelectedBody] = useState("");
  const [loadingRev, setLoadingRev] = useState(false);
  const [currentBody, setCurrentBody] = useState(() => (isPageHistorical ? "" : page.body || ""));
  const [loadingCurrent, setLoadingCurrent] = useState(isPageHistorical);
  const [confirmRev, setConfirmRev] = useState(null);
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    if (!isPageHistorical) {
      setCurrentBody(page.body || "");
      setLoadingCurrent(false);
      return undefined;
    }
    const ac = new AbortController();
    setLoadingCurrent(true);
    apiClient
      .readPage(page.space, page.page, { signal: ac.signal })
      .then(res => {
        if (!ac.signal.aborted) {
          setCurrentBody(res?.page?.body || "");
        }
      })
      .catch(err => {
        if (!ac.signal.aborted) {
          setError(formatFailureMessage(err, "Could not load the current revision."));
        }
      })
      .finally(() => {
        if (!ac.signal.aborted) setLoadingCurrent(false);
      });
    return () => ac.abort();
  }, [
    apiClient,
    page.space,
    page.page,
    page.revision,
    page.shown_revision,
    page.body,
    isPageHistorical,
    reloadTick,
  ]);

  useEffect(() => {
    const ac = new AbortController();
    setLoading(true);
    setError("");
    apiClient
      .pageHistory(page.space, page.page, { signal: ac.signal })
      .then(res => {
        if (ac.signal.aborted) return;
        const rows = Array.isArray(res?.revisions) ? res.revisions : [];
        setRevisions(rows);
        const prior = rows.find(r => r.revision !== page.revision) || rows[0] || null;
        if (prior) setSelectedRev(prior.revision);
      })
      .catch(err => {
        if (!ac.signal.aborted) setError(formatFailureMessage(err, "Could not load page history."));
      })
      .finally(() => {
        if (!ac.signal.aborted) setLoading(false);
      });
    return () => ac.abort();
  }, [apiClient, page.space, page.page, page.revision, reloadTick]);

  useEffect(() => {
    if (!selectedRev) return undefined;
    if (selectedRev === page.revision) {
      setSelectedBody(currentBody);
      setLoadingRev(false);
      return undefined;
    }
    const ac = new AbortController();
    setLoadingRev(true);
    apiClient
      .readPage(page.space, page.page, { revision: selectedRev, signal: ac.signal })
      .then(res => {
        if (!ac.signal.aborted) {
          setSelectedBody(res?.page?.body || "");
        }
      })
      .catch(err => {
        if (!ac.signal.aborted) {
          setError(formatFailureMessage(err, "Could not load that revision."));
        }
      })
      .finally(() => {
        if (!ac.signal.aborted) setLoadingRev(false);
      });
    return () => ac.abort();
  }, [apiClient, page.space, page.page, page.revision, currentBody, selectedRev, reloadTick]);

  return (
    <section data-testid="revision-diff-view">
      <div className="kb-article-title-row" style={{ marginBottom: 14 }}>
        <div>
          <h1 className="kb-article-title" style={{ fontSize: "1.6rem" }}>
            History & Visual Diff — {page.title}
          </h1>
          <div className="kb-brand-sub">
            Compare any earlier revision against current revision r{page.revision}.
          </div>
        </div>
        <button type="button" className="kb-btn kb-btn-sm" onClick={onClose}>
          Back to article
        </button>
      </div>

      {error ? (
        <div className="kb-banner kb-banner-error" role="alert" data-testid="history-error">
          <span>{error}</span>
          <button
            type="button"
            className="kb-btn kb-btn-sm"
            onClick={() => setReloadTick(t => t + 1)}
            data-testid="history-retry-btn"
          >
            Retry
          </button>
        </div>
      ) : null}

      {loading ? (
        <p className="kb-brand-sub" role="status">
          Loading revision history…
        </p>
      ) : (
        <>
          <div className="kb-card">
            <h2 style={{ fontSize: "0.96rem", margin: "0 0 10px" }}>Revisions ({revisions.length})</h2>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {revisions.map(rev => {
                const isSelected = rev.revision === selectedRev;
                const isCurrent = rev.revision === page.revision;
                return (
                  <div
                    key={rev.revision}
                    style={{
                      display: "flex",
                      flexWrap: "wrap",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 8,
                      padding: "8px 10px",
                      borderRadius: 7,
                      background: isSelected ? "var(--kb-accent-soft)" : "var(--kb-surface-muted)",
                    }}
                  >
                    <div>
                      <strong>r{rev.revision}</strong>{" "}
                      <span>{rev.change_kind || "edit"}</span>{" "}
                      <span className="kb-brand-sub">
                        by {formatEditorName(rev.editor)} · {formatLocalTime(rev.created_at_utc)}
                      </span>
                      {rev.change_summary ? (
                        <div className="kb-brand-sub">{rev.change_summary}</div>
                      ) : null}
                    </div>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button
                        type="button"
                        className="kb-btn kb-btn-sm"
                        aria-pressed={isSelected}
                        onClick={() => setSelectedRev(rev.revision)}
                      >
                        {isSelected ? "Comparing" : "Compare"}
                      </button>
                      <button
                        type="button"
                        className="kb-btn kb-btn-sm"
                        onClick={() => onOpenRevision(rev.revision)}
                      >
                        Read r{rev.revision}
                      </button>
                      {!isCurrent && !isSavedAsk ? (
                        <button
                          type="button"
                          className={`kb-btn kb-btn-sm${confirmRev === rev.revision ? " kb-btn-danger" : ""}`}
                          disabled={actionBusy}
                          {...disarmOnLeave(confirmRev === rev.revision, () => setConfirmRev(null))}
                          onClick={() => {
                            if (confirmRev !== rev.revision) {
                              setConfirmRev(rev.revision);
                              return;
                            }
                            setConfirmRev(null);
                            onRevert(rev.revision);
                          }}
                        >
                          {confirmRev === rev.revision ? "Confirm revert" : "Revert"}
                        </button>
                      ) : null}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {selectedRev ? (
            <div className="kb-card">
              <h2 style={{ fontSize: "0.96rem", margin: "0 0 8px" }}>
                Diff: r{selectedRev} → current r{page.revision}
              </h2>
              {loadingRev || loadingCurrent ? (
                <p className="kb-brand-sub" role="status">
                  Loading revision text…
                </p>
              ) : (
                <DiffBlock
                  before={selectedBody}
                  after={currentBody}
                  emptyLabel="This revision matches the current text."
                />
              )}
            </div>
          ) : null}
        </>
      )}
    </section>
  );
}
