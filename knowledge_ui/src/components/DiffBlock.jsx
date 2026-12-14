import React, { useMemo } from "react";
import { visualLineDiff } from "../markdown/diff.mjs";

export function DiffBlock({ before = "", after = "", emptyLabel = "No text changes." }) {
  const diff = useMemo(() => visualLineDiff(before, after), [before, after]);

  if (diff.tooLarge || !Array.isArray(diff.rows)) {
    return (
      <div className="kb-banner kb-banner-warn" role="status">
        <span>This text is too long for a line-by-line comparison. Compare in Raw Markdown instead.</span>
      </div>
    );
  }

  const hasChanges = diff.addedCount > 0 || diff.removedCount > 0;
  if (!hasChanges) {
    return <p className="kb-brand-sub">{emptyLabel}</p>;
  }

  return (
    <div className="kb-diff-table" data-testid="visual-diff">
      {diff.rows.map((row, idx) => {
        const cls =
          row.kind === "added"
            ? "kb-diff-row kb-diff-add"
            : row.kind === "removed"
              ? "kb-diff-row kb-diff-del"
              : "kb-diff-row";
        const sign = row.kind === "added" ? "+" : row.kind === "removed" ? "-" : " ";
        return (
          <div key={idx} className={cls}>
            <span aria-hidden="true">{sign}</span>
            <span>
              {Array.isArray(row.segments) && row.segments.length > 0
                ? row.segments.map((seg, sIdx) => {
                    if (seg.kind === "added") {
                      return (
                        <mark key={sIdx} className="kb-diff-word-add">
                          {seg.text}
                        </mark>
                      );
                    }
                    if (seg.kind === "removed") {
                      return (
                        <mark key={sIdx} className="kb-diff-word-del">
                          {seg.text}
                        </mark>
                      );
                    }
                    return <React.Fragment key={sIdx}>{seg.text}</React.Fragment>;
                  })
                : row.line}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export function ReviewFlagList({ flags = [] }) {
  if (!Array.isArray(flags) || flags.length === 0) return null;
  return (
    <ul style={{ margin: "8px 0 0 18px", padding: 0 }}>
      {flags.map((flag, idx) => (
        <li key={idx}>
          <strong>{flag.label || flag.kind || "Flagged detail"}</strong>
          {flag.field ? ` in ${flag.field}` : ""}
          {flag.line ? ` (line ${flag.line}${flag.column ? `, column ${flag.column}` : ""})` : ""}
        </li>
      ))}
    </ul>
  );
}
