import React from "react";

export function TocRail({ headings = [], activeSlug = "", page = null, onJumpHeading }) {
  return (
    <aside className="kb-toc-rail" aria-label="On this page" data-testid="toc-rail">
      <h2 className="kb-toc-title">On this page</h2>
      {headings.length === 0 ? (
        <p className="kb-brand-sub">No headings in this article.</p>
      ) : (
        <ul className="kb-toc-list">
          {headings.map(item => (
            <li key={item.slug} style={{ paddingLeft: `${Math.max(0, item.level - 1) * 10}px` }}>
              <button
                type="button"
                className={`kb-toc-link${activeSlug === item.slug ? " is-active" : ""}`}
                aria-current={activeSlug === item.slug ? "location" : undefined}
                onClick={() => onJumpHeading?.(item.slug)}
              >
                {item.text}
              </button>
            </li>
          ))}
        </ul>
      )}

      {page ? (
        <div className="kb-section" style={{ marginTop: 22, paddingTop: 14 }}>
          <h3 className="kb-toc-title">Article context</h3>
          <div className="kb-brand-sub" style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <span>
              Space: <strong>{page.space === "personal" ? "Personal" : "Team"}</strong>
            </span>
            <span>
              Revision: <strong>r{page.shown_revision || page.revision}</strong>
            </span>
            <span>
              Links out: <strong>{Array.isArray(page.links) ? page.links.length : 0}</strong>
            </span>
            <span>
              Backlinks: <strong>{Array.isArray(page.backlinks) ? page.backlinks.length : 0}</strong>
            </span>
          </div>
        </div>
      ) : null}
    </aside>
  );
}
