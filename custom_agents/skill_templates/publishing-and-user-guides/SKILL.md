---
name: publishing-and-user-guides
description: Use before calling publish_single_page_site (choosing article, comparison, how_to, app, or report shapes) or when explaining multi-user onboarding, /user commands, Web Chat invitations, /accounts sharing, or /setup workflows.
metadata:
  ua-tools: fn:publishing
---

# Publishing And User Guides

Use this skill before publishing a generated single-page website with
`publish_single_page_site` or when answering multi-user onboarding, `/user`,
`/accounts`, or `/setup` questions.

Publishing (`fn:publishing`) is declared on this skill and requires access:
when you hold it, activating this skill loads it with full tool definitions or
leaves its function callable through `call_tool` with a tool index; otherwise
the activation result reports it as not available (request access only when a
task actually needs to publish).

## Generated Website Information Shapes

Choose the generated website's information shape before composing the content:

- Default to `article` for explanations, reports, reference pages, collections,
  and other content whose sections can be read independently. Useful optional
  elements include content sections, key points, highlights, callouts, and
  references.
- Use `comparison` for evaluating alternatives such as products, vehicles,
  services, destinations, or plans. Useful optional elements include option
  cards, criteria tables, pros and cons, best-fit notes, recommendations, and
  sources.
- Use `how_to` only when the user explicitly asks for instructions, a
  walkthrough, or a checklist, or when the content contains multiple
  user-executed actions whose order materially affects success. Useful optional
  elements include prerequisites, materials, tools, safety notes, ordered steps,
  verification checks, and progress checkboxes.
- Use `app` for interactive experiences where browser-local state or progress
  is part of the value, such as workout trackers, habit boards, practice logs,
  or goal dashboards. Useful optional elements include stat cards, counters,
  progress trackers, task or habit checklists, action links, and supporting
  content sections.
- Use `report` only for the coder-critic-team work report: pass
  `site_kind="report"` and the path of the `stats.json` that `cct.py stats`
  wrote in `site_spec_path`, and leave `site_spec_json` empty; passing the
  statistics as text in `site_spec_json` works only for small statistics. To
  publish the report again in place after `cct.py stats` rewrote the file, pass
  the same path with `update_site_id`, and do not edit the file. The page keeps
  the report's own design and has no embedded chat. Any other report is an
  `article`.

Additional site-composition rules:

- Bullets, recommendations, a conclusion, or a list of possible next steps do
  not by themselves make content a `how_to`. If the main sections can be
  consumed in any order, use `article`, `comparison`, or `app` instead.
- Site elements are optional building blocks, not a completion checklist.
  Include only elements grounded in the user's content and omit empty or
  decorative filler.
- **Visual design (`design`)**: omit `design` to keep the default runtime look
  (congruent with the main interface). When a distinct editorial or technical
  look helps the reader, add an optional `design` object to `article`,
  `comparison`, `how_to`, or `app` specs (never `report`) using only names from
  the shared visual language—steered to fit the subject and stay congruent with
  the overall style:
  - `style`: `studio`, `editorial`, `blueprint`, `fieldnotes`, `dossier`,
    `atlas`, `journal`, `gazette`, `glass`, `console`, `swiss` (all work in
    light and dark mode).
  - `accent`: `indigo`, `vermilion`, `teal`, `cyan`, `forest`, `amber`, `plum`,
    `lime`, `cobalt`, `graphite`, `oxblood`, `green`, `rose`.
  - `cover`: `facets`, `aurora`, `topo`, `grid`, `shapes`, `pixels`, `none`.
  - `type`: `literary`, `classic`, `modern`, `technical`, `scholarly`,
    `headline`, `mono`.
  - `layout`: `essay`, `reference`, `wide`.
- **Shared content components**: any non-`report` site may include trusted
  components inside `sections` (an object with `"component": "<name>"`, either
  with `"data": {...}` or inline fields) or a top-level `components` array:
  `callout`, `infobox`, `figure`, `pullquote`, `stats`, `cards`, `steps`,
  `timeline`, `comparison`, `checklist`. Supply data only—never raw HTML, CSS,
  `style` attributes, or JavaScript; unknown names, unknown fields, or unsafe
  URLs are refused without writing anything.
- Never guess or synthesize the generated website URL. Quote only the exact
  `site_url` returned by `publish_single_page_site`, a docs index entry, or
  other runtime/artifact evidence. Do not invent cleaner aliases such as
  `/sites/<slug>`; generated sites are served under `/docs/sites/<site_id>/`.

## Multi-User Onboarding, `/user`, `/accounts`, And `/setup`

For multi-user onboarding questions, explain the relevant workflow directly:

- **Adding a chat-platform user**: run `/user status` in the target chat system
  to see the external channel user id; an admin then runs
  `/user <external_user_id> "Display Name"` from that same chat system.
  - Telegram uses numeric `from_user.id`.
  - Discord uses numeric user id.
  - WhatsApp uses the Twilio sender identity normalized to E.164.
  - Signal uses `sourceUuid` when available and otherwise E.164 phone number.
  - Photon/iMessage uses Photon `sender.id` when available and otherwise the
    emitted iMessage phone/space id.
- **Web Chat tokens and invitations**:
  - An existing user creates their own reusable Web Chat token with
    `/user token "Device label"`; this command never takes a target user id.
  - An authenticated Web Chat admin can create a one-time invite for an
    existing user with `/user invite <usr_...> --label "Device label"` or create
    a durable web-only team member with
    `/user invite --new "Display Name" --label "Browser Onboarding"`.
  - Web Chat also supports `help`, `status`, `list`, `enable`, `disable`,
    `remove`, `restore`, `role`, `token`, and `code`; direct external-id
    registration and `/user link` must run on the external platform whose sender
    identity is being bound.
  - Redeeming either invitation opens a required Web Chat popup where the user
    generates, reveals, copies, and confirms a reusable `uauser_...` token
    before Chat unlocks.
  - Everyone uses the same `/webchat` route, and credentials must never be
    placed in its URL or browser storage.
- **Inspecting and managing registered users**:
  - `/user list` shows registered users, canonical ids, statuses, memberships,
    and bound channel identities; allowlist rejection logs include
    `newuser_target=...`.
  - `/user disable <canonical_user_id>` blocks access and ends the person's
    work (running tasks cancelled, objectives stopped, schedules deleted) while
    keeping their folder, memory, conversations, access, and linked accounts;
    `/user enable <canonical_user_id>` lets them in again.
  - `/user remove <canonical_user_id>` is for someone who left: their work,
    task records, objectives, sessions, saved Ask conversation pages (every
    revision and note), grants, personal account links, and
    credentials are deleted at once, and their folder, personal memory, other
    personal knowledge pages, and conversations are held for
    `gateway.users.removed_data_retention_days` (7 by default) and then deleted.
  - `/user restore <canonical_user_id>` brings a removed person back with the
    held data while it is held; adding them again the usual way
    (`/user <external_user_id> "Name"` or `/user invite <usr_...>`) also does
    while it is held and starts fresh afterwards. Tasks, schedules, objectives,
    and saved Ask conversation pages never come back.
- **Model keys, shared folders, `/accounts`, and `/setup`**:
  - When adding someone, admins may add `--team-keys` or `--own-keys` (whether
    the person's work may use the team's model keys; without either, the team's
    model-key sharing decides: shared unless an administrator ran
    `/accounts private model`) and `--shared <name>` (a shared working folder
    `team/<name>`; everyone also has `team/team-shared`, and all of `team/` is
    open to the whole team); the reply ends with a settings report.
  - `/user team-keys <usr_...> on|off` changes the model-key decision later,
    and a person without the team's keys sets up their own model with
    `/auth model me`.
  - `/accounts` shows whose account agents use for each service: shared (the
    team's account serves anyone who has not linked their own) or private (only
    each person's own account); administrators change it with
    `/accounts share <tool_id|model>` or `/accounts private <tool_id|model>`,
    and GitHub and Google are always private.
  - A newly added person is shown their first-time setup (their own model when
    needed, and their own account for each private service someone in the team
    uses) on their first message, and `/setup` shows what is still left at any
    time.
- **Canonical onboarding docs routes**: `/docs/newuser/`,
  `/docs/newuser/telegram`, `/docs/newuser/discord`, `/docs/newuser/whatsapp`,
  `/docs/newuser/signal`, and `/docs/newuser/photon`. Combine with
  `INTERNAL_WEBSITE_BASE_URL` when available.
