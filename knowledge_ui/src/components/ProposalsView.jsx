import React, { useEffect, useState } from "react";
import { formatLocalTime } from "../workspace/preferences.mjs";
import { formatFailureMessage } from "../api/session.mjs";
import { DiffBlock, ReviewFlagList } from "./DiffBlock.jsx";

const PAGE_SIZE = 20;

export function ProposalsView({ apiClient, onCountsChanged, onOpenPage }) {
  const [approval, setApproval] = useState(null);
  const [approvalBusy, setApprovalBusy] = useState(false);
  const [approvalMessage, setApprovalMessage] = useState("");
  const [approvalError, setApprovalError] = useState("");

  const [rows, setRows] = useState([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [statusMessage, setStatusMessage] = useState("");

  const [selectedIds, setSelectedIds] = useState(() => new Set());
  const [bulkConfirm, setBulkConfirm] = useState(null);
  const [bulkBusy, setBulkBusy] = useState(false);

  const [activeId, setActiveId] = useState("");
  const [detail, setDetail] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [confirmAction, setConfirmAction] = useState("");
  const [detailBusy, setDetailBusy] = useState(false);
  const [editMode, setEditMode] = useState(false);
  const [editDraft, setEditDraft] = useState({ page: "", title: "", summary: "", tags: "", body: "" });
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    const ac = new AbortController();
    apiClient
      .getAdvanceApproval({ signal: ac.signal })
      .then(res => {
        if (!ac.signal.aborted) setApproval(res?.advance_approval || null);
      })
      .catch(() => {});
    return () => ac.abort();
  }, [apiClient]);

  useEffect(() => {
    const ac = new AbortController();
    setLoading(true);
    setError("");
    apiClient
      .listContributions({ offset, signal: ac.signal })
      .then(res => {
        if (ac.signal.aborted) return;
        const list = Array.isArray(res?.contributions) ? res.contributions : [];
        setRows(list);
        setTotal(Number(res?.total ?? list.length));
        onCountsChanged?.(Number(res?.total ?? list.length));
      })
      .catch(err => {
        if (!ac.signal.aborted) {
          setError(formatFailureMessage(err, "Could not load waiting proposals."));
        }
      })
      .finally(() => {
        if (!ac.signal.aborted) setLoading(false);
      });
    return () => ac.abort();
  }, [apiClient, offset, reloadTick, onCountsChanged]);

  useEffect(() => {
    if (!activeId) {
      setDetail(null);
      return undefined;
    }
    const ac = new AbortController();
    setDetailLoading(true);
    setConfirmAction("");
    setEditMode(false);
    apiClient
      .readContribution(activeId, { signal: ac.signal })
      .then(res => {
        if (!ac.signal.aborted) {
          setDetail(res?.contribution || null);
        }
      })
      .catch(err => {
        if (!ac.signal.aborted) {
          setError(formatFailureMessage(err, "Could not load this proposal."));
        }
      })
      .finally(() => {
        if (!ac.signal.aborted) setDetailLoading(false);
      });
    return () => ac.abort();
  }, [apiClient, activeId]);

  async function toggleAdvanceApproval(nextOn) {
    setApprovalBusy(true);
    setApprovalError("");
    setApprovalMessage("");
    try {
      const res = await apiClient.setAdvanceApproval(nextOn);
      if (res?.advance_approval) setApproval(res.advance_approval);
      setApprovalMessage(res?.message || (nextOn ? "Publishing without asking is on." : "Agents propose again."));
    } catch (err) {
      setApprovalError(formatFailureMessage(err, "The setting was not changed."));
    } finally {
      setApprovalBusy(false);
    }
  }

  function refreshList() {
    setSelectedIds(new Set());
    setBulkConfirm(null);
    setActiveId("");
    setDetail(null);
    setReloadTick(t => t + 1);
  }

  async function decideOne(kind, { edited = false } = {}) {
    if (!detail) return;
    setDetailBusy(true);
    setError("");
    try {
      const hasFlags = Array.isArray(detail.review_flags) && detail.review_flags.length > 0;
      if (kind === "publish") {
        const payload = {
          base_revision: detail.current?.revision ?? detail.base_revision ?? 0,
          confirm_review: hasFlags,
        };
        if (edited) {
          payload.edited = true;
          payload.title = editDraft.title.trim();
          payload.summary = editDraft.summary.trim();
          payload.body = editDraft.body;
          payload.tags = editDraft.tags
            .split(",")
            .map(s => s.trim())
            .filter(Boolean);
          if (detail.kind === "create" && editDraft.page.trim()) {
            payload.page = editDraft.page.trim();
          }
        }
        await apiClient.publishContribution(detail.contribution_id, payload);
        setStatusMessage(`Published proposal for ${detail.title || detail.page}.`);
      } else {
        await apiClient.withdrawContribution(detail.contribution_id, {});
        setStatusMessage(`Withdrew proposal for ${detail.title || detail.page}.`);
      }
      refreshList();
    } catch (err) {
      setError(formatFailureMessage(err, "Could not complete this decision."));
    } finally {
      setDetailBusy(false);
    }
  }

  async function runBulk(action) {
    setBulkBusy(true);
    setError("");
    try {
      let targetItems = [];
      if (action === "publish_all") {
        let cursor = 0;
        while (cursor < total || cursor === 0) {
          const res = await apiClient.listContributions({ offset: cursor });
          const batch = Array.isArray(res?.contributions) ? res.contributions : [];
          targetItems.push(...batch);
          cursor += batch.length;
          if (batch.length === 0 || cursor >= Number(res?.total ?? 0)) break;
        }
      } else {
        targetItems = rows.filter(r => selectedIds.has(r.contribution_id));
      }

      let done = 0;
      for (const item of targetItems) {
        if (action === "withdraw_selected") {
          await apiClient.withdrawContribution(item.contribution_id, {});
        } else {
          const hasFlags = Array.isArray(item.review_flags) && item.review_flags.length > 0;
          await apiClient.publishContribution(item.contribution_id, {
            base_revision: item.base_revision ?? 0,
            confirm_review: hasFlags,
          });
        }
        done += 1;
      }
      setStatusMessage(
        action === "withdraw_selected"
          ? `Withdrew ${done} proposal${done === 1 ? "" : "s"}.`
          : `Published ${done} proposal${done === 1 ? "" : "s"}.`,
      );
      refreshList();
    } catch (err) {
      setError(formatFailureMessage(err, "Bulk proposal action did not finish."));
    } finally {
      setBulkBusy(false);
    }
  }

  const allOnPageSelected =
    rows.length > 0 && rows.every(r => selectedIds.has(r.contribution_id));
  const selectedFlaggedCount = rows.filter(
    r => selectedIds.has(r.contribution_id) && Array.isArray(r.review_flags) && r.review_flags.length > 0,
  ).length;

  return (
    <section data-testid="proposals-view">
      <h1 className="kb-article-title" style={{ fontSize: "1.8rem", marginBottom: 14 }}>
        My proposals
      </h1>

      {approval ? (
        <div className="kb-card" data-testid="advance-approval-box">
          <div className="kb-switch-row">
            <div>
              <strong>Publishing without asking</strong>
              <div className="kb-brand-sub">{approval.description || approval.notice}</div>
            </div>
            {approval.available ? (
              <label style={{ display: "inline-flex", alignItems: "center", gap: 8, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={Boolean(approval.on)}
                  disabled={approvalBusy}
                  onChange={e => toggleAdvanceApproval(e.target.checked)}
                />
                <span>Let agents publish team pages without asking</span>
              </label>
            ) : null}
          </div>
          {approvalMessage ? (
            <div className="kb-brand-sub" style={{ marginTop: 8 }} role="status">
              {approvalMessage}
            </div>
          ) : null}
          {approvalError ? (
            <div className="kb-banner kb-banner-error" style={{ marginTop: 8 }} role="alert">
              <span>{approvalError}</span>
            </div>
          ) : null}
        </div>
      ) : null}

      {statusMessage ? (
        <div className="kb-banner kb-banner-ok" role="status">
          <span>{statusMessage}</span>
        </div>
      ) : null}
      {error ? (
        <div className="kb-banner kb-banner-error" role="alert">
          <span>{error}</span>
        </div>
      ) : null}

      {rows.length > 0 ? (
        <div className="kb-card">
          <div style={{ marginBottom: 8 }}>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 8, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={allOnPageSelected}
                onChange={e => {
                  const next = new Set(selectedIds);
                  for (const row of rows) {
                    if (e.target.checked) next.add(row.contribution_id);
                    else next.delete(row.contribution_id);
                  }
                  setSelectedIds(next);
                  setBulkConfirm(null);
                }}
              />
              <span>Select all on this page</span>
            </label>
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            <button
              type="button"
              className="kb-btn kb-btn-primary kb-btn-sm"
              disabled={selectedIds.size === 0 || bulkBusy}
              onClick={() => {
                if (bulkConfirm !== "publish_selected") {
                  setBulkConfirm("publish_selected");
                  return;
                }
                runBulk("publish_selected");
              }}
            >
              {bulkConfirm === "publish_selected"
                ? `Confirm publish ${selectedIds.size}${selectedFlaggedCount ? ` (${selectedFlaggedCount} flagged)` : ""}`
                : `Publish selected (${selectedIds.size})`}
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-danger kb-btn-sm"
              disabled={selectedIds.size === 0 || bulkBusy}
              onClick={() => {
                if (bulkConfirm !== "withdraw_selected") {
                  setBulkConfirm("withdraw_selected");
                  return;
                }
                runBulk("withdraw_selected");
              }}
            >
              {bulkConfirm === "withdraw_selected"
                ? `Confirm withdraw ${selectedIds.size}`
                : `Withdraw selected (${selectedIds.size})`}
            </button>
            <button
              type="button"
              className="kb-btn kb-btn-sm"
              disabled={total === 0 || bulkBusy}
              onClick={() => {
                if (bulkConfirm !== "publish_all") {
                  setBulkConfirm("publish_all");
                  return;
                }
                runBulk("publish_all");
              }}
            >
              {bulkConfirm === "publish_all"
                ? `Confirm publish all (${total})`
                : `Publish all (${total})`}
            </button>
          </div>
        </div>
      ) : null}

      {loading ? (
        <p className="kb-brand-sub">Loading waiting proposals…</p>
      ) : rows.length === 0 ? (
        <p className="kb-brand-sub">No proposals are waiting for your review.</p>
      ) : (
        <div className="kb-card">
          {rows.map(row => {
            const flagged = Array.isArray(row.review_flags) && row.review_flags.length > 0;
            return (
              <div
                key={row.contribution_id}
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 10,
                  padding: "8px 0",
                  borderBottom: "1px solid var(--kb-border)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                  <input
                    type="checkbox"
                    aria-label={`Select ${row.title || row.page}`}
                    checked={selectedIds.has(row.contribution_id)}
                    onChange={e => {
                      const next = new Set(selectedIds);
                      if (e.target.checked) next.add(row.contribution_id);
                      else next.delete(row.contribution_id);
                      setSelectedIds(next);
                      setBulkConfirm(null);
                    }}
                  />
                  <div>
                    <button
                      type="button"
                      className="kb-btn kb-btn-sm"
                      onClick={() => setActiveId(row.contribution_id)}
                    >
                      {row.title || row.page}
                    </button>{" "}
                    <span className="kb-brand-sub">
                      ({row.kind} · team/{row.page} · {row.agent_type} · {formatLocalTime(row.created_at_utc)})
                      {flagged ? " · flagged for review" : ""}
                    </span>
                  </div>
                </div>
              </div>
            );
          })}

          {total > PAGE_SIZE ? (
            <div style={{ display: "flex", justifyContent: "space-between", marginTop: 10 }}>
              <span className="kb-brand-sub">
                Showing {offset + 1}–{Math.min(total, offset + rows.length)} of {total}
              </span>
              <div style={{ display: "flex", gap: 6 }}>
                <button
                  type="button"
                  className="kb-btn kb-btn-sm"
                  disabled={offset <= 0}
                  onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                >
                  Prev
                </button>
                <button
                  type="button"
                  className="kb-btn kb-btn-sm"
                  disabled={offset + PAGE_SIZE >= total}
                  onClick={() => setOffset(offset + PAGE_SIZE)}
                >
                  Next
                </button>
              </div>
            </div>
          ) : null}
        </div>
      )}

      {detailLoading ? <p className="kb-brand-sub">Loading proposal details…</p> : null}

      {detail ? (
        <div className="kb-card" data-testid="proposal-detail">
          <div className="kb-article-title-row">
            <div>
              <h2 style={{ margin: 0, fontSize: "1.2rem" }}>
                {detail.title || detail.page} ({detail.kind})
              </h2>
              <div className="kb-brand-sub">
                Proposed page: team/{detail.page} · by {detail.agent_type}
              </div>
            </div>
            {detail.current ? (
              <button
                type="button"
                className="kb-btn kb-btn-sm"
                onClick={() => onOpenPage("team", detail.page)}
              >
                Open current page
              </button>
            ) : null}
          </div>

          {detail.change_summary ? (
            <p style={{ marginTop: 10 }}>
              <strong>Why (from {detail.agent_type}):</strong> {detail.change_summary}
            </p>
          ) : null}

          {Array.isArray(detail.review_flags) && detail.review_flags.length > 0 ? (
            <div className="kb-banner kb-banner-warn" role="alert">
              <div>
                <strong>Flagged details requiring confirmation:</strong>
                <ReviewFlagList flags={detail.review_flags} />
              </div>
            </div>
          ) : null}

          {editMode ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 10 }}>
              {detail.kind === "create" ? (
                <label>
                  <span className="kb-brand-sub">Page name</span>
                  <input
                    className="kb-input"
                    value={editDraft.page}
                    onChange={e => setEditDraft(d => ({ ...d, page: e.target.value }))}
                  />
                </label>
              ) : null}
              <label>
                <span className="kb-brand-sub">Title</span>
                <input
                  className="kb-input"
                  value={editDraft.title}
                  onChange={e => setEditDraft(d => ({ ...d, title: e.target.value }))}
                />
              </label>
              <label>
                <span className="kb-brand-sub">Summary</span>
                <input
                  className="kb-input"
                  value={editDraft.summary}
                  onChange={e => setEditDraft(d => ({ ...d, summary: e.target.value }))}
                />
              </label>
              <label>
                <span className="kb-brand-sub">Tags (comma-separated)</span>
                <input
                  className="kb-input"
                  value={editDraft.tags}
                  onChange={e => setEditDraft(d => ({ ...d, tags: e.target.value }))}
                />
              </label>
              <label>
                <span className="kb-brand-sub">Markdown</span>
                <textarea
                  className="kb-textarea"
                  value={editDraft.body}
                  onChange={e => setEditDraft(d => ({ ...d, body: e.target.value }))}
                />
              </label>
              <div style={{ display: "flex", gap: 8 }}>
                <button
                  type="button"
                  className="kb-btn kb-btn-primary kb-btn-sm"
                  disabled={detailBusy}
                  onClick={() => decideOne("publish", { edited: true })}
                >
                  {detailBusy ? "Publishing…" : "Publish edited version"}
                </button>
                <button type="button" className="kb-btn kb-btn-sm" onClick={() => setEditMode(false)}>
                  Cancel edit
                </button>
              </div>
            </div>
          ) : (
            <>
              <DiffBlock
                before={detail.current?.body || ""}
                after={detail.kind === "archive" ? detail.current?.body || "" : detail.body || ""}
                emptyLabel={
                  detail.kind === "archive"
                    ? "Archive proposal keeps the current page text."
                    : "No body differences."
                }
              />
              <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 12 }}>
                <button
                  type="button"
                  className="kb-btn kb-btn-primary kb-btn-sm"
                  disabled={detailBusy}
                  onClick={() => {
                    const needsSecondClick =
                      Array.isArray(detail.review_flags) && detail.review_flags.length > 0;
                    if (needsSecondClick && confirmAction !== "publish") {
                      setConfirmAction("publish");
                      return;
                    }
                    decideOne("publish");
                  }}
                >
                  {detailBusy
                    ? "Publishing…"
                    : confirmAction === "publish"
                      ? "Confirm publish with flagged details"
                      : "Publish"}
                </button>
                {detail.kind !== "archive" ? (
                  <button
                    type="button"
                    className="kb-btn kb-btn-sm"
                    disabled={detailBusy}
                    onClick={() => {
                      setEditDraft({
                        page: detail.page || "",
                        title: detail.title || "",
                        summary: detail.summary || "",
                        tags: Array.isArray(detail.tags) ? detail.tags.join(", ") : "",
                        body: detail.body || "",
                      });
                      setEditMode(true);
                    }}
                  >
                    Edit, then publish
                  </button>
                ) : null}
                <button
                  type="button"
                  className={`kb-btn kb-btn-sm${confirmAction === "withdraw" ? " kb-btn-danger" : ""}`}
                  disabled={detailBusy}
                  onClick={() => {
                    if (confirmAction !== "withdraw") {
                      setConfirmAction("withdraw");
                      return;
                    }
                    decideOne("withdraw");
                  }}
                >
                  {confirmAction === "withdraw" ? "Confirm withdraw" : "Withdraw"}
                </button>
              </div>
            </>
          )}
        </div>
      ) : null}
    </section>
  );
}
