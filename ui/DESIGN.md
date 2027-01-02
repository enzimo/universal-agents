---
name: Universal Agents Design System
version: 3
surface: main-interface-and-shared-visual-language
tokens:
  color:
    ink: "#10201c"
    muted: "#334942"
    surface_panel: "rgba(247, 255, 252, 0.28)"
    surface_panel_strong: "rgba(255, 255, 255, 0.44)"
    border_outer: "rgba(229, 255, 247, 0.32)"
    border_inner: "rgba(28, 69, 60, 0.14)"
    ocean: "#075985"
    ocean_mid: "#0284c7"
    ocean_light: "#7dd3fc"
    green: "#16a34a"
    green_dark: "#0f766e"
    gold_brand: "#f6c84c"
    amber: "#b7791f"
    danger: "#b91c1c"
    dark_ink: "#f2f7f8"
    dark_muted: "#adc1c8"
    dark_ui_canvas: "#070b0e"
    dark_panel: "#0b151b"
    dark_panel_strong: "#10232d"
    dark_panel_raised: "#173440"
    dark_border: "#367287"
    dark_primary: "#087697"
    dark_focus: "#62d5f3"
    dark_ember: "#f0a35a"
    dark_danger: "#b94850"
    dark_system_text: "#c8cfd2"
  radius:
    default: 10px
    compact: 7px
    modal: 14px
  shadow:
    frosted: "0 34px 120px rgba(3, 28, 42, 0.34)"
  typography:
    chrome_family: "Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    heading_weight: 880
    control_weight: 800
---

# Universal Agents Design System

Visual design rules for the Universal Agents browser interface and the shared
visual language used by agent-generated pages. Behavioral, protocol, and
security enforcement boundaries live in `README_ARCHITECTURE.md` (see
"Browser and UI security boundaries") and the test suite; numeric tuning
constants live in their owning source files.

## Design Intent

- The main interface feels like a calm, high-agency console, not a marketing
  landing page. Prefer utility, clarity, and steady progress over decoration.
- **One design for the main interface:** onboarding, launch/status, Web Chat,
  Settings, broker pages, Docs, and the `/knowledge` chrome share one coherent
  design language (frosted functional surfaces over the polygonal mesh on the
  main shell, and a calm editorial chrome on `/knowledge`).
- **Shared visual language for agent-generated pages:** knowledge page designs
  and generated sites under `/docs/sites/` may choose any look from the shared
  visual language (`visual_language/registry.json`,
  `visual_language/visual_language.css`), steered to fit the subject and stay
  congruent with the overall style, with no agent-supplied JavaScript, CSS,
  `style` attributes, or raw HTML.
- Decoration must never hurt legibility. Text and controls stay readable over
  every active theme and background.

## Background System

- Full-screen product surfaces use the saved polygonal mesh background:
  **Dark metallic** (checked-in default) and **Diffuse light** (complete
  selectable theme).
- **Dark metallic** renders a faceted 3D sheet of brushed metal plates lit by
  one rectangular softbox light (`assistant_gateway/onboarding_web/assets/metallic_mesh.js`).
  Faces stay broad plates (never narrow slivers), lit via corner interpolation
  with chamfered edges, slow drift and smooth edge swaps in Web Chat and
  onboarding, and a static **Basic background** 2D fallback (also used when
  WebGL2 is unavailable).
- **Diffuse light** pairs a four-source diffuse color field with a slow
  grayscale polygonal mesh whose perimeter vertices stay pinned to the viewport
  edges (`assistant_gateway/onboarding_web/assets/appearance.js`).
- `ui.onboarding.appearance` in `instance_config.yaml` provides the signed-out
  and onboarding baseline; signed-in users keep their own preference across
  Web Chat, Runtime Controls, the config editor, and Docs (**Reset to Defaults**
  reveals the baseline without modifying `instance_config.yaml`).
- Web Chat and onboarding retain configured motion (static under reduced
  motion); Docs, default generated sites, config editor, and standalone broker
  pages use a static mesh.
- Apply `appearance.js` in `<head>` after theme styles before body paint.
  Identical settings must not restart the background; real theme changes repaint
  immediately.
- Standalone broker pages (`secure_tool_broker/auth_pages.py`) match the
  frosted compact card style and embedded static mesh, with the footer
  `"Goes straight to the secure broker, not to the chat or agents."` on the
  left and a quiet **Decline** text button on the right (long-lived
  `/auth model` and `/upgrade` pages use **Close** top and bottom and state
  their lifetime instead of a countdown). Inline card view (`?view=card`) drops
  the outer header, mesh, and countdown while keeping the footer.

## Interface Motion

Implemented by `assistant_gateway/onboarding_web/assets/ui_motion.js`,
`panel_motion.js`, `intro_word.js`, `glass_mesh.js`, and `styles.css`.

- Motion is slow, low-contrast, and mostly plays once. Turning off **Interface
  Animation** in Settings → Appearance (`data-ui-motion`) or enabling system
  `prefers-reduced-motion` stops all motion immediately; content never depends
  on motion.
- Motion accents (`--ua-motion-accent`) and frosted glass tokens
  (`--ua-glass-base`, `-edge`, `-start`, `-end`, `-outline` in `styles.css`)
  adapt automatically to both themes and custom palettes.
- Dark main panes and all popups carry subtle accent corner brackets. Small and
  medium popups open and close through a frosted glass-triangle shatter effect
  (`panel_motion.js`); large windows (such as Settings or full-screen mobile
  dialogs) appear and dismiss plainly.
- Never clip flex/grid overflow solely to contain an effect.
- Newly sent chat messages arrive over a short theme-tinted mesh; replies fade
  in under a faint scan line. History loads never replay arrival animations.
- **Team activity mesh** (`activity_mesh.mjs`) sits in the Web Chat sidebar
  above the account row, driven by the shared live team-status feed
  (`team_activity.mjs`): the center triangle glows gold (`#f6c84c`) for the
  team lead, and each busy worker lights a triangle in its stable agent-type
  color with accessible class names.
- **Onboarding intro** ("Universal Agents") and **Web Chat sign-in greeting**
  (time-of-day greeting plus browser-remembered first name, with a **Not
  <name>?** reset link) form letter by letter via `intro_word.js` using an SVG
  outer-stroke filter (never `-webkit-text-stroke`). Any click or key skips
  directly to the finished state; without motion, the static word and form show
  immediately.

## Layout

- Onboarding uses a centered frosted application window wide enough for real
  forms, with a left step rail on desktop and a compact top rail on mobile.
- Long onboarding tabs use one top-anchored scroll pane so expanded sections
  never vertically center the body or hide earlier fields; embedded scroll
  regions are acceptable for long accordions such as Communication.
- Keep headings and subheaders aligned to the main content margin, and do not
  bunch controls against the left edge of wide panes.

## Typography

- **Interface chrome** uses `Inter` with system-ui fallbacks (`styles.css`).
  Page content in `/knowledge` and styled generated sites may use the bundled
  type pairings from `visual_language/registry.json`.
- **Title Case** applies to interface labels, navigation tabs, buttons, and
  chrome section headings (excluding short connectors like `a`, `the`, `and`,
  `or`, `to`, `of`, `for`, `with`, `in`). Author-written page headings in
  knowledge pages and generated sites keep the author's capitalization.
- Do not end interface headings with a period. Avoid negative letter spacing.
- Subheaders span the content width using `--muted` or stronger contrast.

## Frosted Surfaces

- Functional UI panels sit on frosted glass (`styles.css`): translucent pale
  fill in light mode, **Deep Ocean + Ember** blue-black hierarchy in dark mode
  (`#070b0e` canvas, `#0b151b` panes, `#10232d` controls, `#173440` raised/hover
  controls, `#367287` interactive borders, `#62d5f3` focus/links, `#f2f7f8`
  primary text, `#adc1c8` supporting text).
- Use cards only for repeated items, modals, accordions, and control groups; do
  not nest decorative cards inside cards.
- Never lower the opacity of an entire control to show a disabled or locked
  state; style disabled surfaces and text explicitly so labels remain legible.

## Popups and Information Buttons

- Information affordances use a small circular `i` button opening a frosted
  popup or modal with accessible close, Escape dismissal, and focus return.
- Keep essential helper copy visible inline rather than hiding it behind hover
  icons. Avoid native browser `title` tooltips for important explanations.

## Errors and Results

Applied consistently across Web Chat, Settings, Inbox, onboarding, broker
pages, `/knowledge`, and generated sites:

- **Failures stay inline:** show every failure at the top of the part the
  person was working in (form, card, row, dialog, or step), scrolled into view
  when needed (`action="#<form-id>"` on full-page broker forms), replacing any
  previous error for that part. Whole-page blockers appear at the top of the
  page. Never show a failure only in a disappearing toast or console.
- **Success feedback:** inline `.status` lines (`role="status"`, neutral—never
  red or amber) are standard for form saves and workflow decisions; lightweight
  non-blocking **success toasts** are allowed for quick UI confirmations (such
  as cycling reading width or copying a link) as long as failures still stay
  inline.
- **Appearance:** failures use the danger color (`#b91c1c` light, `#b94850`
  dark) with `role="alert"` and plain words—never color alone.
- **Failure copy order:** (1) what did not happen, (2) plain-language cause
  (keeping unknown causes explicitly unknown), (3) concrete next step, (4)
  quoted service answer when helpful, and (5) codes/digests/exception types in
  a collapsed **Technical Details** disclosure. Never show secrets, keys,
  tokens, or raw stack traces.
- **Form recovery:** preserve non-secret user inputs after a failure while
  clearing secret fields; inline results stay visible until the next action in
  that part.

## Controls

- **Buttons:** ocean-blue primary actions (`#087697` in dark mode) with white
  text; bordered secondary buttons (`#10232d` / `#173440` in dark mode); deep
  crimson (`#b91c1c` / `#b94850`) destructive actions; green reserved for final
  launch or resume actions. Ember (`#f0a35a`) marks active states, slider
  thumbs, and dark-mode hover/focus edges.
- **Disabled buttons:** disabled buttons stay outlined with readable muted text
  at full opacity (meeting WCAG AA contrast against their surface, and AAA in
  high-contrast mode where supported) rather than fading a solid accent fill
  with lowered opacity.
- **Scrollbars and native controls:** root styles set `color-scheme` (`light`
  or `dark`, resolving system mode from `prefers-color-scheme`) so browser
  scrollbars and native form controls match the active theme.
- **Message composer send shortcut:** `Cmd+Enter` on Mac and `Ctrl+Enter`
  elsewhere send in every message composer, while plain `Enter` and
  `Shift+Enter` add a new line; ignore `Enter` during IME composition
  (`isComposing`) and key repeats (`repeat`).
- **Busy states:** server-confirmed mutations enter a visible busy state on the
  first click (`aria-busy="true"`, disabled button and mutually exclusive
  siblings, compact progress ring beside a specific label like **Saving…** or
  **Approving…**, stable button width). Reduced motion renders a static ring.
- **Secret inputs:** start masked with one inline reveal/hide eye button inside
  the right edge (`aria-pressed`, never submits the form) across onboarding,
  Web Chat, and broker pages (`secure_tool_broker/account_links.py`,
  `auth_pages.py`). Generated-token inputs add inline generate/copy icon
  buttons.
- **Toggles, sliders, and modifier hints:** toggles use ocean blue when on and
  neutral gray when off; sliders share one track/fill/thumb system (`styles.css`);
  modifier-key hints clear on key release, blur, or page hide.
- **Temporary expiry and consent grids:** broker credential expiry and access
  **Keep for later tasks** controls share one three-column grid (checkbox,
  wrapping label, inline select, muted helper text under the label) so
  checkboxes align with the first line of their label on narrow screens.

## Attention counts

Every control leading to items waiting for the signed-in person shows the exact
count (`settings_support.mjs` `createAttentionCount`; zero hides the badge—never
`"0"` or a dot without a number):

| Count | Shown on |
| --- | --- |
| Requests to decide plus unread notices | **Inbox** tab, Settings cog |
| Proposals waiting for the person | **My proposals** tab on Knowledge, **Knowledge** link, Settings cog |

- Tabs and links show a round `settings-tab-count` pill (ocean with white text
  in light mode, light cyan with dark text in dark mode) without shifting row
  height; the Settings cog shows the sum in an attention-yellow corner pill
  whose accessible name lists each part.
- Informational list totals stay in list text, never in badges. Counts use
  lightweight server count endpoints and never create a conversation.

## Settings

- Opens above Web Chat from the cog with primary rail tabs in order: **Inbox**,
  **Access**, **Accounts**, **Team**, **Tasks**, **Memories**, and
  **Appearance**, followed by the **Chat Alerts** switch, page links
  (**Workspace**, **Knowledge** when enabled, **Runtime**, and **Status** for
  administrators/owners), and **Log out** last.
- Reopens the last selected tab in the current session (initial tab **Inbox**,
  reset on sign-out). Deep links (`/webchat?view=inbox#access_request=<id>`,
  `/webchat?view=access#agent=<type>`) open their target after sign-in and
  restore `/webchat` in the address bar without deciding anything.
- **Pagination:** Settings lists (Memories, Access views, Tasks queues,
  procedure proposals, workflows, notices) show at most 20 rows per page
  (`settings_support.mjs`, `pagination.js`: arrow icons + up to 5 page numbers
  with `aria-current="page"`, no "Page X of Y" prose).
- **Refresh indicator:** list refreshes replace the Refresh label with a
  rotating indicator (static under reduced motion) at fixed width without
  transient "Loading…" banners or dialog height jumps.
- **Tasks:** groups active work by agent (**TeamArchitect** first), marks
  concurrent-lane tasks **Concurrent**, shows **Waiting on:** reasons and live
  coordination claims, collapses **Finished tasks** (10 per page) below active
  work, and puts inline **Remove** / **Stop and remove** / **Purge this queue**
  confirmations beside each row/queue without automatic retries on timeout.
- **Team:** shows live presence (green Available, amber Busy, red Exiting, gray
  Paused/Not accepting work, always paired with words), **Defined agent
  classes**, **MCP Connections** and **Hosted MCP Servers**, admin-only
  **Installed procedures** proposals (showing **Add** only when built-in code
  matches the registry), and **File Retention** + **Storage warnings**
  controls.
- **Memories:** **Personal** and **Team** secondary tabs, newest-updated first,
  showing read-only `Short version agents see: <summary>` when present, inline
  editing bound to record digest, and two-step delete confirmation on the same
  button (`access_inbox.mjs`). A personal memory carries one worded chip
  (`.memory-mark`): green **Fine to mention in groups**, or amber **Sensitive**,
  **Sensitive · suggested** (an agent's mark) and **Not reviewed · treated as
  sensitive**. Until the person decides, an amber card also offers **Keep
  sensitive** and **Fine to mention**; the editor has an **In group chats**
  select.
- **Appearance:** visible **Color Theme** picker plus **Customize Theme** (left
  drawer over the live background; **Cancel**/Escape reverts, **Done** saves,
  **Regenerate Mesh** on its own row above Cancel/Done, **Share settings** YAML
  copy/apply via `UAAppearance.settingsText`), **Interface Animation**, and
  **Live Working Status** toggles.

## Inbox

Settings → **Inbox** (`access_inbox.mjs`) holds **Access requests** (stating
nothing is approved until chosen) and paged **Notices**. Every request card
uses one compact layout: title + right status badge (**Needs your decision** or
**Waiting for <who>** with no buttons), inline metadata strip
(`.access-review-details`), optional detail sections, compact (~30px)
shadow-free decision buttons scoped to `.access-review-card`, and a card
message line. Render all server and agent text as plain text.

### Access Request Cards

- Plain-word title naming who asks for what (and both agents when asking on
  behalf of a worker).
- Details in order: **Tool or service** (with catalog description), **Access**
  (**read**, **read and change**, **full**), **For whose work**, **How long**,
  **Asked**, followed by **What this changes** (including interaction with
  existing grants), an optional lacks-access warning, and **Why (from
  <agent>)**.
- Per-grant rows show **Keep for later tasks** + **How long** select (and
  **TeamLead may hand this on to workers without asking you** on TeamLead's own
  requests).
- Decision area: single-line **Note (optional)**, **Approve** (primary),
  **Approve reading only** (secondary, when above read), and **Deny** (danger),
  followed by gateway-authored **What each choice does** lines wired via
  `aria-describedby` (`assistant_gateway/access_choice_effects.py`).

### Proposal Cards

- Sections in order (omitted when empty): **New tools**, **Access** (with
  per-row Keep boxes), **Restrictions**, **Folders to register**, and
  **Credentials to link**. Broadening items carry amber text chips (**New
  host**, **Private address**, **Full access**, **Can hand on**, **Runs code**).
- Buttons: **Approve all** (primary) and **Deny** (danger). Post-approval
  account-link forms appear as inline broker cards in chat (with **Show in the
  conversation** in Inbox, fallback **Choose the credential** links when not
  embeddable, **"Checking whether the credential form finished…"** settling
  status near expiry, and plain completion lines once closed).

### Delivery Request Cards

- Title `"<name> wants to put <file> into your folder"` (or `<receiver>'s
  folder` for admins), details (**Size**, **Destination** `received/<sender>/`,
  **Copy or move**), and **Approve** / **Deny**.

### Staged Change Cards

- Title `"<agent> asks to make a change: <title>"`, **Asked**, **What this
  changes**, **Why (from <agent>)**, and **Approve** / **Deny**. Chat
  announcements lead with the gateway-authored one-line summary.

### Change Review Cards

- Opened via `ask_about_change` on concurrent field conflicts; shows record
  name, **Current values**, **Planned change**, agent question, and
  server-bound **Keep current**, **Use this change**, and **Stop request**.

### Host Join and Team Link Cards (Planned: Phases 5 and 6)

- Admin-only compact Inbox cards for remote worker host joins (`host.join`) and
  cross-team/external adapter links (UA NATS leaf over TLS or A2A 1.0 over
  HTTPS), showing amber warning chips, key/card metadata strip, matching
  **Verification code box**, optional **Agreement limits** (direction, local
  team, quota, expiry), clearly labeled optional **Suggestion from TeamLead**,
  and gateway-authored **What each choice does**.
- Admin-only **Create Administrator Invite** in Settings → Team explains
  unpinned (confirmation card) vs. key-pinned (auto-admit on key proof) invites.

### Decisions, Links, and Notices

- Decided cards collapse to one outcome line (**Approved for this task**,
  **Approved reading only**, **Denied**, **Withdrawn**, or **Approved, not
  applied** with reason); errors keep the card and note open.
- **Notices** open on **Unread** (with an **Unread** / **All** switch), carry
  an `"<n> unread"` chip, bulk **Select all on this page**, **Mark selected as
  read**, and two-step **Mark all as read**, plus per-row **Mark as read** and
  two-step **Remove access** on grant notices.
- Friendly mode (`authorization.presentation.mode: friendly`) uses plain words
  (**access**, **for this task**, **keep for later tasks**, **hand on**,
  **block**, **remove access**); `technical` mode additionally reveals exact
  IDs, levels, lifetimes, and digests.

## Accounts Page

Settings → **Accounts** (`accounts_view.mjs`) renders the same read-only
gateway rows as `/accounts`: model keys first, then each service with
**Service** (name + tool ID), **Sharing** (**Shared**, **Private**, **Always
shared**, **Always private**), **Team account**, and **Your own** (status or
exact `/link` command). Narrow screens render labeled cards.

## Access Page

Settings → **Access** (`access_map.mjs`) uses compact secondary tabs (**By
Agent Type**, **By Person**, **By Tool**, **Files**), each paged at 20 items.

- **By Agent Type** starts with **TeamLead's standing access for your work**
  starter-profile radios and (when present in catalog) the immediate-save
  **Let TeamLead clean up my history without asking** switch, followed by one
  card per agent type and per scheduled job holding access. Groups appear in
  order: **Standard for its role**, **For your work**, admin-only **For
  <name>'s work** / **For everyone's work**, and **Blocks**, with two-step
  **Remove** / **Remove block** and an inline **Add a block** form.
- **By Person** lists each person's grants and blocks (members see only their
  own). **By Tool** lists tool metadata, account ownership (never secrets), and
  paged operations. **Files** shows **Shared by you**, **Shared with you**, and
  **Data folders** (with admin Add/Remove controls; shown standalone under
  **Access Control Is Off** when authorization is disabled).

## Status

`/webchat?view=status` (`status_page.mjs`) is an admin/owner-only read-only
view using the Workspace Files frame. Current findings sort **Problem** (red),
**Warning** (amber), **Note** (gray), always pairing the presence dot with its
word, summarized in chips above a 20-per-page list with **What to do:** steps
and collapsed **Technical Details**. Unreachable sources show in a red
`warning-callout` above the list.

## Knowledge Page

`/webchat?view=knowledge` (`knowledge_page.mjs`) is the classic Web Chat
Knowledge view, kept alongside `/knowledge` with a link between them.

- Uses the Workspace Files frame with **New page**, **Refresh**, **Log out**,
  and **Team**, **Personal**, and **My proposals** (with pending count badge)
  tabs plus **Home** and **All pages** navigation. Each space opens its `home`
  page full width; **All pages** toggles the 20-row paginated search directory
  with **Current pages** / **Archived pages** filter (rows keep full height
  above a fixed pagination footer).
- Viewer renders escaped Markdown with leading YAML front matter stripped
  (`knowledge_render.mjs`), turning `[[links]]` in text nodes into link-styled
  buttons and keeping missing targets as muted `"(no page yet)"`. URLs keep
  space, page ref, and optional revision (never a person ID).
- Editing uses the inline editor (preserving raw front matter), two-step
  confirmations for Archive/Revert/Withdraw/flagged publish, line-by-line
  proposal diffs (`+`/`-`, never color alone), the **Let agents publish team
  pages without asking** switch, and **My proposals** bulk Publish/Withdraw
  controls. Saved Ask conversation pages (`ask_conversation:` front matter)
  display a read-only banner and metadata summary, hide Edit/Revert/Add note,
  and keep Archive and status-only Restore.

## Standalone Knowledge Workspace (`/knowledge`)

`/knowledge` (`knowledge_ui/`) is the editorial Knowledge workspace served
alongside `/webchat?view=knowledge` with full workflow parity (create, edit,
history & visual diff, proposals, Wiki Health, browser ZIP exports) and a link
to the classic view.

- **Chrome vs. page canvas:** `/knowledge` chrome (top bar, left sidebar,
  contents rail, modals, Design panel, and Ask window) uses one clean editorial
  UI styled with Inter (`knowledge_ui/src/styles/workspace.css`), no polygonal
  mesh, and solid surfaces. Inside the article canvas, pages may apply any
  design from the shared visual language (`visual_language/registry.json`,
  `visual_language/visual_language.css`).
- **Zero external requests:** all app JS, CSS, Mermaid (`securityLevel: "strict"`),
  KaTeX fonts, and bundled local typefaces (`Inter`, `Fraunces`, `Newsreader`,
  `JetBrains Mono`, `Instrument Serif`, `Space Grotesk`, with SIL OFL license
  texts in `THIRD_PARTY_LICENSES.txt`) are served locally under
  `/knowledge-assets/` with `Cache-Control: no-store` and a strict CSP
  (`default-src 'self'`, `script-src 'self'`, `font-src 'self'`,
  `img-src 'self' data: blob:`, `object-src 'none'`, `frame-ancestors 'none'`,
  `base-uri 'none'`).
- **Reading preferences (`knowledge_ui/src/workspace/preferences.mjs`):**
  stored per browser in `localStorage` under `ua.knowledge.workspace.prefs.v2`
  and edited in the top-bar **Reading preferences** popover:
  - **Appearance:** Light (default), Dark, or System (`prefers-color-scheme`),
    setting root `color-scheme` (`light` or `dark`) so browser scrollbars and
    native form controls match the active theme.
  - **Reading width:** Page's choice, Comfortable (~66ch), **Wide** (~112ch,
    layout up to ~1760px; **default**), or Full (100%).
  - **Text size:** S, M (default), or L.
  - **Toggles:** Sidebar on/off, Contents rail and margin notes on/off, Page
    designs on/off, and **High contrast** on/off (also honoring
    `prefers-contrast: more`).
  - **Reader always wins:** reader width, appearance, high contrast, and
    page-designs-off preferences always override a page's `design:` front
    matter.
  - **Keyboard shortcuts (`knowledge_ui/src/workspace/shortcuts.mjs`):** `W`
    cycles reading width (with a short non-blocking success toast), `[` toggles
    the sidebar, `/` moves to the sidebar page search (showing the sidebar
    first when it is hidden), `?` opens the **Keyboard shortcuts** dialog,
    `Cmd/Ctrl+J` opens or minimizes Ask (capturing any active article
    selection), `Cmd/Ctrl+S` saves the page being edited, `Esc` closes the
    popover or the navigation drawer or minimizes Ask, and `Cmd/Ctrl+K` opens
    the quick switcher. Single-key shortcuts never fire while focus is inside
    an input, textarea, select, or editor.
  - **Shortcut hints:** every visible hint and the **Keyboard shortcuts**
    dialog (also opened by the top bar's `?` button and from the quick
    switcher) read one list, `WORKSPACE_SHORTCUTS`, and name the person's own
    keys: `⌘K` on Apple devices and `Ctrl+K` elsewhere. Never hard-code one
    platform's key name. The dialog marks single-key shortcuts as turned off
    when that preference is off. Hints are hidden on narrow screens.
- **Finding pages:**
  - **Sidebar page list (`Sidebar.jsx`):** the search box shows a `/` key hint
    while empty and a clear button while it holds text (`Esc` clears it too).
    Rows already listed stay on screen, dimmed, while a search or page change
    loads. An empty list always says why and offers the next step: **Create
    the first page** in an empty space, **Clear search** when nothing matches,
    or **Show current pages** when there are no archived pages. The footer
    shows a plain count (`12 pages`, `3 matches`) and adds **Prev**/**Next**
    only when the list spans more than one screenful.
  - **Quick switcher (`CommandPalette.jsx`):** options sit under **Pages** and
    **Actions** group labels, with a short page list while nothing is typed so
    the actions stay in view, a key hint row at the bottom, and a last
    **Create page “<typed text>”** action once the search has answered and no
    page has that title.
- **Narrow screens (780px and below):** the article comes first. The sidebar
  becomes a navigation drawer that the sticky top bar's **Menu** button opens
  over the page with a dimmed backdrop; it closes on **Close menu**, the
  backdrop, `Esc`, or going to a page, and it leaves the saved sidebar
  preference alone (`NARROW_LAYOUT_MEDIA_QUERY` in `preferences.mjs` must match
  the stylesheet breakpoint).
- **Two-step confirmations:** **Archive** and **Revert** arm on the first click
  and run on the second; moving focus away or pressing `Esc` disarms them
  (`disarmOnLeave` in `workspace/focus.mjs`).
- **Page designs and the Design panel (`DesignPanel.jsx`):**
  - Stored as a validated leading `design: {style, accent, cover, type, layout}`
    YAML front-matter block (`visual_language/design.py`,
    `knowledge_ui/src/visual_language/frontMatter.mjs`).
  - **11 styles** (each with light and dark versions): Studio, Editorial,
    Blueprint, Field notes, Dossier, Atlas, Journal, Gazette, Glass, Console,
    Swiss. **13 accents**, **7 covers** (`facets`, `aurora`, `topo`, `grid`,
    `shapes`, `pixels`, `none`), **7 type pairings** (`literary`, `classic`,
    `modern`, `technical`, `scholarly`, `headline`, `mono`), and **3 layouts**
    (`essay`, `reference`, `wide`).
  - The Design panel offers split light/dark style thumbnails, a light/dark
    preview toggle, accent swatches, cover/type/layout pickers, a "Preview as a
    reader who turned page designs off" toggle, and a live YAML preview. Saving
    updates only the `design:` block (preserving unrelated front matter and
    body verbatim) and creates an ordinary page revision, so agent design edits
    on team pages go through normal proposal review.
- **Shared visual-language components (`visual_language/components.py`, `knowledge_ui/src/visual_language/components.mjs`):**
  - Pages may include fenced `ua-<component>` YAML blocks for the 10 trusted
    components: `callout`, `infobox`, `figure`, `pullquote`, `stats`, `cards`,
    `steps`, `timeline`, `comparison`, `checklist`.
  - Trusted code escapes all text, validates fields and URLs, and renders
    structural `data-vl-*` HTML (zero `style`, `class`, `id`, or script
    attributes); unrecognized/invalid blocks degrade safely to escaped code.
    The TipTap visual editor and Raw Markdown mode round-trip front matter and
    `ua-*` blocks untouched.
- **Ask window (`AskWindow.jsx`, `viewContext.mjs`, `session.mjs`):**
  - Floating, header-draggable, resizable, dockable to the side, minimizable to
    a pill showing the active section, and closable.
  - Backed by a dedicated per-person Web Chat thread (`Ask · Knowledge · <name>`,
    resolved via `POST /api/web-chat/knowledge/ask-thread` and visible in Web
    Chat's thread list), sending messages through `POST /api/web-chat/chat`
    with an optional Protocol 1.4 `knowledge_view` payload and streaming
    replies + live progress over Web Chat's existing SSE and live-progress
    routes.
  - Shows a **The agent sees** strip (page + revision chip, lockable section
    chip labeled **Section: \<title\> · Follows scrolling** when following,
    **Section: \<title\> · From your selection** while a text selection holds
    the section, or **Section: \<title\> · Locked** with a lock icon when
    locked, paired with a circular `i` information button that opens a frosted
    explanation popup with accessible close, Escape dismissal, and focus return
    (no hover-only `title` tooltip), ellipsis truncation so long headings never
    widen the window, and inner padding on the chip row so keyboard focus
    outlines are never clipped; visible block chips; and a removable selection
    chip kept highlighted via the CSS Custom Highlight API), a **Share my view**
    switch,
    a **What's sent** JSON preview, quick actions (**Explain this**,
    **Summarize**, **Find sources**, **Suggest an edit**), and a persisted
    **Sent with** stamp on each sent message that survives page reload.
  - Composer sends on `Cmd+Enter` (Mac) or `Ctrl+Enter` (elsewhere) while plain
    `Enter` and `Shift+Enter` add a new line (auto-growing the input up to its
    cap, re-measuring when docking or resizing changes width, ignoring IME
    composition and key repeats, and returning focus to the input after sending
    from the Send button). The **Send** button shows the platform shortcut
    (`⌘↵` / `Ctrl+↵`, hidden at narrow widths so the single-line placeholder
    never wraps) with matching `title`, `aria-label`, `aria-keyshortcuts`, and
    a screen-reader composer hint, using a solid high-contrast accent fill when
    enabled and an outlined, full-opacity readable state when disabled. Ask
    scroll areas use thin, theme-colored scrollbars (`scrollbar-width: thin`
    and `scrollbar-color` from `--kb-*` tokens, plus `::-webkit-scrollbar`
    rules for engines without `scrollbar-color`); long URLs and links wrap
    without horizontal scrolling on the log while code blocks, tables
    (including inline-code cells), wide block and inline KaTeX math, and
    visual-language components scroll inside their own boxes, separated from
    the quick-action row by spacing and a thin top divider.
  - Header adds **History** and **New conversation** buttons (disabled while
    Ask is sending, waiting for an answer, or starting a new conversation).
    **New conversation** saves the current Ask conversation into the person's
    personal knowledge space (splitting long threads into linked parts), locks
    and archives the Web Chat thread, and opens a fresh Ask thread; notices and
    save failures render in a non-scrolling banner slot directly beneath the
    Ask header above `.kb-ask-log` so header errors stay visible without
    scrolling, and keyboard focus moves to the composer on success or back to
    **New conversation** on refusal. **History** uses `aria-expanded` and
    `aria-controls` (no conflicting `aria-pressed`) to open a panel with a real
    `<h2>` heading, `aria-labelledby` semantic list (`<ul>`/`<li>`/`<button>`),
    and `role="status"` loading indicator showing the newest 25 saved
    conversation pages ordered by conversation end time (title without repeated
    part suffixes, date, message count, and single part count when split);
    pressing **Back** or `Escape` closes History first and returns focus to
    **History**, and activating a row opens that page and moves focus to the
    article heading.
  - **Saved Ask conversation pages in the reader (`ArticleReader.jsx`, `askConversation.mjs`):**
    render a **Saved Ask conversation** read-only banner and top metadata panel
    (start/end time, message count, last linked page with revision and title,
    up to the first 20 asked pages in order and 10 created proposals within the
    2 KB front-matter limit with `+N more` counts when trimmed, thread name, and
    previous/next part navigation when split), hide **Edit**, **Design**,
    **Revert**, and **Add an open note**, keep **Archive**, status-only
    **Restore** (without opening the editor), **History & Diff**, **Refresh**,
    and allow opening Ask on the saved page normally to start a new conversation
    about it.
  - Marks the active section on the page and places a per-heading **Ask**
    button on section headings (hidden at rest and revealed on heading hover or
    keyboard focus on hover-capable devices; faintly visible and tappable under
    `@media (hover: none)` on touch screens) alongside a floating **Ask about
    this** selection bar.
  - Renders page-qualified citations as clickable chips (current-page chips
    scroll to and flash the cited passage; other-page chips open that page),
    inline proposal cards for pending team contributions created during the
    conversation, and **Now looking at <Page>** dividers when navigating.
- **Visual Markdown editor:** TipTap live Markdown editor with `/` insert menu,
  `[[` wikilink autocomplete, floating selection toolbar, persistent **Table:**
  toolbar (disabled with inline hint outside tables to prevent layout shift),
  and one-click **Raw Markdown** toggle. The editor's action bar
  (`PageEditorShell.jsx`) sticks to the top while a long page scrolls (not on
  narrow screens, where the top bar is the sticky row), shows **Unsaved
  changes** or **No changes yet** beside **Save**, and shows the save shortcut
  on the button. A new page opens with the cursor in **Title**; saving without
  a title says so inline and moves focus there.

## Workspace Files

`/webchat?view=files` (`workspace_browser.js`, `workspace_file_actions.mjs`)
titles the view **Your files** for members (`team/` and own folder) and
**Workspace** for administrators (`team/`, `agents/`, and own folder).

- Two-pane layout (lazy file tree left, read-only viewer right; stacked on
  narrow screens) keeping folder expansion in place while browsing.
- Narrow tree rows clip filename stems before the last extension and reveal the
  full name in a frosted tooltip on hover/focus without horizontal tree scroll.
- The tree carries no action buttons. The preview header places **Download**,
  **Share…**, and **Send…** (for permitted files/folders) at top right as ghost
  icon+word buttons opening frosted modal dialogs.
- Markdown uses Web Chat's escaped renderer; source/config files use a wrapped
  read-only code pane with optional no-wrap toggle; HTML previews render in a
  sandboxed iframe (see `README_ARCHITECTURE.md` for path-filtering and iframe
  CSP rules). Deep links (`/webchat?view=files&path=...&download=1`) expand
  parents, select the file, and strip `download=1` after starting download.

## Visual Access Reviews

Shared `workflow_graph.mjs` renderer in chat (**Your Access Plan** inline card)
and on `/workflows/<id>`:

- Presents a validated dependency map (no canvas panning required; linear
  dependency order on narrow screens) leading with the agent receiving access
  and **Requested by TeamArchitect** as secondary context.
- Every state pairs text and icon (**Connected**, **Needs your choice**,
  **Needs approval**, **Ready**, **Not selected**, **Blocked**, **Completed**).
  Circular `i` buttons open frosted dialogs with **Why this is needed**, **What
  it allows**, and dependencies while keeping critical facts (account,
  recipient, duration, cost, posting behavior) visible outside popups.
- **Review Ready Requests** reuses the Inbox cards (`access_inbox.mjs`) with
  **Approve All** / **Deny All** and preserves selections while closed. Steps
  done outside Universal Agents show **Mark Done** on the full workflow page.
- On failure, retains the map, names the failed step and next valid action
  (offering **Check publication result** rather than auto-retrying uncertain
  external posts), and offers **Download Diagnostic Logs** (bounded, redacted
  server export; see `README_ARCHITECTURE.md`).

## Time And Expiration Displays

- Never show raw ISO timestamps as primary visible text; format readable local
  times (with timezone label when ambiguity matters) and keep raw timestamps in
  data attributes, APIs, or collapsed diagnostics.
- Short-lived sessions, broker pages, and setup tokens show live `m:ss`
  countdowns (computed from machine-readable expiry, updated every second,
  switching cleanly to `expired`), using normal text weight without relying on
  color alone.

## Onboarding Flow

- **Welcome** shows **Color Theme** before **Customize Theme** (same left
  drawer as Settings). The step rail unlocks completed/current steps only.
- **Let's Begin** offers new-setup and migration paths (including **Import a
  team export** with radio file picker, revealable passphrase, and inline team
  ID rename when needed) plus the always-visible **Secrets come from the
  environment (Docker secrets). Don't write team.env.** toggle card. Skipped
  import fields list under **Not imported:**.
- **Runtime Basics** gates **Next** on connection testing, keeps **Supports
  Images**, **Supports Audio**, and **Supports Files** as separate toggles, and
  uses an editable reasoning-effort field beside a numeric context-window input
  (`>= 1024`).
- Collapsed **Advanced Setup** disclosures sit at the bottom of Runtime Basics,
  Safety, Communication, Team, and Secrets with real config/env bindings.
  **Safety** has no switch to disable the secure tool broker.
- **Team** keeps TeamArchitect locked on, lets users pick specialists, and
  validates optional skill repo URLs on leave. **Secrets** shows the **Share
  accounts with people you add** toggle card with catalog-backed per-service
  rows (locked rows for always-private/always-shared services).
- **Review** summarizes choices, highlights missing environment secrets as a
  blocking alert when applicable, unlocks downloads after finalization, and
  switches on completion to **Open Status** pointing at the public website
  origin.

## Communication Accordions

- One toggleable accordion row per channel, animating smoothly and sizing to
  expanded content so rows never clip controls behind later channels.
- Selected/open tab text uses ocean blue; `Set as default delivery channel`
  stays compact; voice settings sit above channel selection.
- Setup walkthroughs use numbered steps and new-tab links; Web Chat needs no
  walkthrough. Unready channels stay disabled with an availability note.

## Web Chat

`/webchat` (`chat.js`, `chat_thread_list.mjs`, `chat_transcript_view.mjs`,
`chat_transcript_window.mjs`, `styles.css`):

- Fills the viewport height with compact gaps, responsive single-column
  collapse below `900px`, and slightly more translucent dark panes than
  onboarding (keeping >= 4.5:1 text contrast over bright mesh plates; light
  mode uses a pale backing behind the thread list).
- **Sidebar:** brand/UA lockup (opens config editor) and Settings cog at top;
  **New Chat**; two stacked thread containers — scrollable primary (**Needs
  you** in attention gold/Ember, **Pinned**, **Recent**) and bottom-settled
  collapsible **Snoozed**, **Dismissed**, and (when present) **Archived** for
  locked saved Ask threads (compact single-line rows; selecting an archived
  saved Ask thread shows a read-only banner linking to its `/knowledge` page
  and disables the composer, rename, and placement actions) —
  followed by the team activity mesh and compact account row (display name,
  connection status, server-supplied release version).
- **Thread rows:** deterministic two-letter colored monogram badge
  (`.thread-monogram`), title, optional **Woke** pill, relative age, and
  second-line **agent trail** (`agent_trail.mjs`: up to 6 overlapping colored
  triangles for turns; pulsing while working; static with a contrasting danger
  ring `.is-needs-input` when waiting on the person) followed by waiting
  reason, working agent names, or plain-text snippet. Unread rows use green
  (`.has-unread`) or gold (`.has-attention`) border glow.
- **Row menu & preview:** right-click / long-press / `Shift+F10` menu
  (`chat_thread_menu.mjs`) holds Pin, Snooze submenu (with custom date/time
  dialog), Dismiss/Restore, Rename, and Delete (archives without deleting
  history), with menu errors in a live region above the list
  (`chat_thread_status.mjs`). Mouse hover opens a frosted preview card
  (`chat_thread_preview.mjs`, dismissible with Escape, never on touch or on the
  open thread).
- **Transcript & windowing:** loads newest 50 durable messages on select,
  echoes submitted messages locally anchored by `session_sequence` (showing
  lowercase red **not delivered** after 15 s if unacknowledged), and slides a
  bounded DOM window (`chat_transcript_window.mjs`, pinning active broker
  frames so scrolling never clears form input) with a floating **Jump to
  latest** pill. **Web Chat guide** sits above the transcript with
  syntax-colored slash-command links.
- **Composer:** transparent dark textarea, paperclip + `@` thread-reference
  toolbar buttons (`#message-attach-button`, `#message-reference-button`),
  drag/drop/paste file attachment rail, drag-and-drop thread drop zone
  (`.is-thread-drag-over`, distinct from OS file drops via
  `application/x-ua-thread-ref`), keyboard-accessible `@thread` listbox picker
  (`#thread-reference-picker`, `role="listbox"` / `role="option"`, arrow-key
  scroll-into-view, showing title, relative age/short date, and section badge),
  removable compact Thread Reference Chips (`#message-thread-references`,
  title + relative age/short date, capped at 5 deduplicated entries excluding
  the active thread, hidden rather than cleared while visiting a read-only
  chat, preserved on slash commands/`?` and failed sends, and synced with
  failed-message **Retry** removals), ocean-blue Send button (turning green on
  hover or while the send modifier `Cmd/Ctrl+Enter` is held), and the
  thread-level **Run concurrently** switch below Send (locked while a request
  is open in that thread). Failed sends show an inline **Retry** beside the
  bubble.
- **Markdown & copy:** escapes raw HTML, renders headings/lists/tables/code/
  autolinks cleanly (never absorbing trailing `**` into URLs), bolds slash
  commands outside code, and provides icon-only copy buttons for raw markdown.
- **Broker pages inside chat (`assets/broker_card.mjs`):** credential,
  account-link, sign-in, `/auth model`, and `/upgrade` pages render inline as
  calm neutral cards wrapping the broker's sandboxed iframe with a muted reason
  line above and `m:ss remaining` + **Open in its own tab** below, collapsing
  to a single status line when finished or declined (non-framed external steps
  use `.message-transient-notice.is-link-card`).
- **Runtime Controls (`/webchat?view=objectives`):** shares Web Chat's shell
  and session with Objectives, Schedules (ascending next-fire order, wrapped
  cards, pause-until row above actions), and MCP tabs.
- **Config editor (`/edit config`):** full-height YAML editor with aligned
  highlighting overlay, save/download/reload/backup controls, and confirmed
  restart.

### Access Review Cards in Web Chat

- Renders the compact Inbox card (`is-compact`) inside the announcement System
  message with zero nested card borders (separated by a thin top divider on
  `.chat-access-review`).
- Shows the one-line summary, an inline status + warning-chip row
  (`.access-review-status-row`), any lacks-access warning, a closed-by-default
  **Details** toggle (keeping `aria-describedby` wired from choice buttons to
  their explanation lines), and compact (~30px) decision buttons.
- Collapses after a decision to `is-compact is-decided` showing outcome,
  decider, any active inline-card prompt or fallback credential link, settling
  status near expiry, and plain completion lines.

### Chat live connection

- One authenticated SSE connection per open Chat page showing **Connected** or
  **Disconnected** beside account controls (full status in `title`, polite
  announcement on state change only). Reconnects from the last durable event
  cursor without creating conversations or duplicating announcements, and stops
  cleanly on sign-out.

### Live Working Status bubble

- Temporary non-persisted bubble (`chat_live_progress.mjs`) below the latest
  message while the viewed thread is busy (and not waiting on the person):
  cool slate surface with `1.5px` dotted outline, bounded scrolling viewport,
  high contrast in both themes (`tests/web_chat_live_progress_probe.cjs`),
  concise header (`Working`, `Delegating`, `Synthesizing`), delegation counter
  row (`Responded: X/N`), and capped TeamLead-only steps (`aria-live="off"` on
  the scrolling list so timers/thoughts never interrupt screen readers;
  `aria-live="polite"` on header/summary).
- Controlled per browser by **Settings → Appearance → Live Working Status**
  (`ua.webchat.liveWorkingStatus.v1`, on by default).

## Performance Dashboards

- Dense operator-first analytical workspace retaining shared typography, color
  tokens, frosted surfaces, static/calm mesh, and keyboard accessibility while
  giving charts most of the viewport without nested cards.
- Core views: **Prediction River**, log-scaled **Reality Map**, **Surprise
  Radar**, **Stop Decision Matrix**, **Shadow Lab**, endpoint/model matrix,
  task-anatomy timeline, learning timeline, and **Investigation Workbench**
  (keeping organic vs. experimental runs distinct).
- Color semantics (always paired with shapes/labels): ocean blue for
  predictions, green for verified in-envelope outcomes and useful runaway
  stops, gold for headroom, red for harmful underprediction or false stops,
  gray for censored/non-comparable outcomes. Always show sample count, window,
  freshness, and uncertainty beside aggregates.
- Collapsible **Ask Performance** analyst panel shows active filters and data
  timestamp, cites queries/run IDs, and distinguishes measured facts from
  interpretations (read-only; see `README_ARCHITECTURE.md`).

## Docs

- Served under `/docs/` (with dynamic `/docs/skills/` and `/docs/sites/`
  indexes; no legacy top-level `/skills/` or `/sites/` routes) on the internal
  website host, preserving Material navigation with frosted cards, a wider
  desktop reading pane (~1.5x Material default), static polygonal background,
  and Inter typography.
- Skill cards bound visible titles/descriptions cleanly, separate workspace,
  managed, and **Built-in runtime skills**, and never imply documentation
  grants tools. Generated-site index cards show each site's human-readable
  manifest title while keeping the canonical site ID in the link target.

## Generated Sites

- Published via `publish_single_page_site` under `/docs/sites/<site_id>/` for
  kinds `article`, `comparison`, `how_to`, `app`, and `report`.
- **Visual language support:** when `design` is omitted, generated sites use
  the default Docs/runtime theme (static polygonal mesh, frosted surfaces,
  Inter) congruent with the main interface. For `article`, `comparison`,
  `how_to`, and `app`, the spec may optionally choose a `design` (`style`,
  `accent`, `cover`, `type`, `layout`) and include any of the 10 shared
  visual-language content components (`callout`, `infobox`, `figure`,
  `pullquote`, `stats`, `cards`, `steps`, `timeline`, `comparison`,
  `checklist`), steered to fit the subject and stay congruent with the overall
  style.
- Styles and local fonts are served from `/docs/assets/ua-visual-language.css`
  and `/docs/assets/fonts/*.woff2` with zero external requests. Trusted Python
  code renders all HTML and SVG covers; agent specs supply names and plain data
  only (no JavaScript, CSS, `style` attributes, or raw HTML).
- Render only optional elements backed by real content; never add empty cards
  or filler metrics. Browser-local interactive state (`how_to` / `app`) is
  convenience state, not a durable team record.
- **Work reports (`report` kind)** are the deliberate exception: they keep the
  coder-critic work report's own design (owned by `coder-critic-team` in
  `../ua-skills`, synced via `scripts/sync_work_report_renderer.py`), with no
  mesh, theme assets, or embedded chat.

## Device OAuth During Onboarding

- Inline state inside the Runtime Basics card (never a separate app): shows
  provider, explicit connect action (to avoid popup blocking), visible
  verification URL and user code fallback, live countdown, status, and
  connection test. Uses ocean-blue primary actions, reserves error color for
  denied/expired/failed states, and stops polling on step leave or completion.

## Team transfer review

`assistant_cli team review` and onboarding's **Import a team export** share
`team_review.js` and `team_review.css` on the standard configuration shell with
opaque alternating record rows.

- Per-record selection checkboxes preserve selections across filters; editable
  settings show as YAML, memories as text, and schedules as Markdown with one
  fenced YAML block.
- **Import selected records** (or **Import and start the team** in onboarding)
  stays disabled until saved edits and schedule confirmations pass validation;
  all controls disable during the import request.
- Refusals, dependency reasons, and missing environment secrets show clearly in
  text; partial credential failures never imply full success. Security
  boundaries (loopback token, digest verification, private review folder) live
  in `README_ARCHITECTURE.md`.

## Objective Work Dashboard

- Light, responsive, information-dense workspace on the shared frosted shell
  showing outcome, evidence-based progress (never invented percentages),
  current focus, success criteria, and plan subgoals before diagnostics.
- Separates cumulative tool-call usage, material-work allowance, and
  checkpoint reserve; renders only server-returned lifecycle actions with
  two-step confirmation for Abandon/Delete; and shows manager-projected
  schedule assignment and automatic-creation policy badges cleanly in wrapped
  metadata rows.

## Offline installation guides

`docker-compose-setup.html` embeds the static light mesh, an exact copy of
`metallic_mesh.js` (verified by tests), and the agent mark so it runs offline
with zero external assets. Keeps full setup distinct from quickstart, separates
local vs. hosted paths, uses tinted bordered disclosures with Show/Hide steps
labels (animated smoothly; instant under reduced motion), and never collects
credentials or stores config in browser storage.

### Status colors and repeated records

- Schedules: green Enabled, amber Paused, slate Disabled, danger **Not
  running** (with a `warning-callout` explaining why and how to fix it when
  overdue/stuck). Always pair color with the status word.
- Actions: Resume/Enable green, Pause amber, Disable slate, Delete red; Memory
  Edit uses primary blue and Delete uses two-step danger.
- Alternate repeated rows and cards with opaque fills (`#101c24` / `#18343b`
  dark; `#f4f8f9` / `#e0efed` light) via shared list-row CSS tokens.

## Access Requests in Chat Channels

- Announced once in the task's own conversation (or owner's proactive chat when
  they can decide), otherwise Inbox only. Uses the same plain words as Inbox
  cards (one-line gateway-authored summary for staged changes; **What each
  button does:** list for access requests).
- Telegram and Discord attach native decision buttons (**Allow for this task**,
  **Allow and keep**, **Allow reading only**, **Deny**; **Approve all as
  proposed** / **Deny** for proposals) plus **Open Inbox** on HTTPS, removing
  buttons and appending the outcome once decided. Web Chat renders the compact
  review card inline. Access requests show no countdown or deadline.

## Do

- Keep copy readable over all backgrounds and themes.
- Use ocean blue as the main chrome action and focus color.
- Keep controls aligned and stable while helper text or busy states appear.
- Reuse shared CSS tokens, `visual_language`, and UI helpers rather than
  duplicating styles.
- Show every failure inline in red at the top of the part the person worked in,
  with what failed, why, and what to do (see **Errors and Results**).

## Do Not

- Do not expose preview/export controls in production onboarding.
- Do not use native browser `title` tooltips for core explanations.
- Do not let dynamic helper text shift neighboring controls out of alignment.
- Do not let decoration hurt legibility or nest decorative cards inside cards.
- Do not make headings or controls rely on washed-out gray text.
- Do not allow agent-supplied JavaScript, CSS, `style` attributes, or raw HTML
  in knowledge pages or generated sites.
- Do not show a failure only at the top of a long page, in a disappearing
  toast, or as plain uncolored text.
