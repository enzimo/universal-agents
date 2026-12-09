/**
 * Settings > Team > File Retention: how long the team keeps chat uploads,
 * scratch files and saved tool outputs, and when people and administrators
 * hear that stored data grows (assistant_gateway.file_retention).
 *
 * Every signed-in member sees the numbers. The form appears only when the
 * gateway says this person may change them (`can_change`, from their current
 * roles), never from client state. Chat uploads follow a change at the
 * gateway's next cleanup, within six hours; the manager reads scratch and
 * saved tool output retention when it starts, so those numbers apply after
 * the next restart. Storage warnings apply from their next check: each
 * person's storage notice (`person_step_gb`, measured daily; 0 is off),
 * team-owned storage notices (`team_step_gb`, measured daily; 0 is off), and
 * the Status page's warning and problem levels (`nearing_limit_percent`
 * below `nearly_full_percent`).
 *
 * All server text is set with textContent, never as HTML.
 */

import { element, failureMessage, setStatusLine, text } from "./settings_support.mjs";

export const FILE_RETENTION_API = "/api/web-chat/file-retention";
export const FILE_RETENTION_TITLE = "File Retention";
export const FILE_RETENTION_INTRO = "How long the team keeps files people send in chat, the temporary "
  + "files agents leave in scratch folders (which include copies of files sent to people), and the "
  + "tool outputs agents save while they work. Older files are deleted; conversations themselves are kept. "
  + "0 keeps them forever. Storage warnings tell people and administrators as stored data grows.";
export const FILE_RETENTION_ADMIN_ONLY = "Only administrators change how long files are kept.";
export const FILE_RETENTION_SAVED = "Saved. Chat uploads follow the new number at the next cleanup, "
  + "within six hours, and schedule receipts apply at the next hourly check. Scratch files, saved tool "
  + "outputs, and the other database record retention groups apply after the next restart. Storage "
  + "warnings apply from their next check.";
export const SAVED_OUTPUTS_HELP = "Large tool results, long tool output from conversations, research results "
  + "and run folders. Applies after the next restart. Lowering the number deletes the older outputs at the next "
  + "maintenance run; when it is first turned on, nothing is deleted for 7 days.";
export const ROW_RETENTION_TITLE = "Database record retention";
export const ROW_RETENTION_HELP = "Quiet scheduled runs, audit and access history, activity events, and "
  + "execution records apply after the next restart, with a 3-day count-only dry run and one silent "
  + "administrator Inbox notice when first turned on or re-enabled after 0. Schedule receipts apply at "
  + "the next hourly check without a restart or 3-day dry run. Human chats, completed human tasks, unread "
  + "notices, lasting grants, and knowledge revisions are always kept.";
export const STORAGE_WARNINGS_TITLE = "Storage warnings";
const DEFAULT_ROW_DAYS = {
  quiet_scheduled_runs_days: 14,
  audit_history_days: 90,
  activity_events_days: 45,
  schedule_receipts_days: 14,
  execution_records_days: 60,
};
const LOAD_FAILED = "File retention could not be loaded because the gateway returned no explanation. "
  + "Select Refresh to try again.";
const SAVE_FAILED = "File retention was not saved. Check the numbers and try again.";
const DEFAULT_MAX_DAYS = 3650;
const DEFAULT_MAX_STEP_GB = 10000;

let idSequence = 0;
function uniqueId(prefix) {
  idSequence += 1;
  return `${prefix}-${idSequence}`;
}

/** "Kept forever", "1 day" or "90 days". */
export function retentionText(days) {
  const value = Number(days);
  if (value === 0) return "Kept forever";
  return `${value} ${value === 1 ? "day" : "days"}`;
}

/** "Every 5 GB", or "Off" for 0. */
export function stepText(gigabytes) {
  const value = Number(gigabytes);
  return value === 0 ? "Off" : `Every ${value} GB`;
}

/** A whole number from `min` to `max`, or null. */
export function parsedWhole(value, min, max) {
  const raw = text(value);
  if (!/^\d+$/.test(raw)) return null;
  const number = Number(raw);
  return number >= min && number <= max ? number : null;
}

/** A whole number of days from 0 to `max`, or null. */
export function parsedDays(value, max) {
  return parsedWhole(value, 0, max);
}

/** What is wrong with the storage warning numbers, or "" when they can be saved. */
export function storageWarningsProblem(values, maxStep) {
  if (values.person_step_gb === null || values.team_step_gb === null) {
    return `Enter a whole number of GB from 0 (no notices) to ${maxStep}. Nothing was saved.`;
  }
  if (values.nearing_limit_percent === null || values.nearly_full_percent === null) {
    return "Enter a whole percent from 1 to 100. Nothing was saved.";
  }
  if (values.nearing_limit_percent >= values.nearly_full_percent) {
    return "The warning level must be below the problem level. Nothing was saved.";
  }
  return "";
}

function labeledField(document, label, control, help) {
  const field = element(document, "label", "memory-editor-field");
  field.append(element(document, "span", "memory-editor-label", label), control);
  if (help) field.append(element(document, "small", "memory-editor-help", help));
  return field;
}

function numberInput(document, className, value, min, max) {
  const input = element(document, "input", "memory-editor-input " + className);
  input.type = "number";
  input.min = String(min);
  input.max = String(max);
  input.step = "1";
  input.inputMode = "numeric";
  input.value = String(value);
  return input;
}

function daysInput(document, value, max) {
  return numberInput(document, "file-retention-days", value, 0, max);
}

function warningInput(document, value, min, max) {
  return numberInput(document, "storage-warning-number", value, min, max);
}

/**
 * Connects the File Retention section. `client` is the Settings client from
 * settings_support.mjs. The Team panel calls `load()` with each refresh and
 * `clear()` at sign-out.
 */
export function createFileRetentionControls({ container, client, browser = globalThis }) {
  const document = browser.document;
  const state = { version: 0 };

  const title = element(document, "h4", "settings-subsection-title", FILE_RETENTION_TITLE);
  title.id = uniqueId("settings-file-retention-title");
  container.setAttribute("aria-labelledby", title.id);
  const status = element(document, "p", "settings-status file-retention-status");
  status.setAttribute("aria-live", "polite");
  status.hidden = true;
  const body = element(document, "div", "file-retention-content");
  container.replaceChildren(title, element(document, "p", "settings-subsection-copy", FILE_RETENTION_INTRO),
    status, body);

  // ui/DESIGN.md: a failure is an alert, a success a neutral status.
  function setStatus(message, isError) {
    status.setAttribute("role", message && isError ? "alert" : "status");
    setStatusLine(status, message, isError);
  }

  function readOnlyView(payload) {
    const rows = element(document, "dl", "file-retention-values");
    rows.append(
      element(document, "dt", "", "Chat uploads"), element(document, "dd", "", retentionText(payload.upload_days)),
      element(document, "dt", "", "Scratch files"), element(document, "dd", "", retentionText(payload.scratch_days)),
      element(document, "dt", "", "Saved tool outputs"), element(document, "dd", "", retentionText(payload.output_days)),
      element(document, "dt", "", "Quiet scheduled runs"),
      element(document, "dd", "", retentionText(payload.quiet_scheduled_runs_days ?? DEFAULT_ROW_DAYS.quiet_scheduled_runs_days)),
      element(document, "dt", "", "Audit and access history"),
      element(document, "dd", "", retentionText(payload.audit_history_days ?? DEFAULT_ROW_DAYS.audit_history_days)),
      element(document, "dt", "", "Activity events"),
      element(document, "dd", "", retentionText(payload.activity_events_days ?? DEFAULT_ROW_DAYS.activity_events_days)),
      element(document, "dt", "", "Schedule receipts"),
      element(document, "dd", "", retentionText(payload.schedule_receipts_days ?? DEFAULT_ROW_DAYS.schedule_receipts_days)),
      element(document, "dt", "", "Execution records and artifacts"),
      element(document, "dd", "", retentionText(payload.execution_records_days ?? DEFAULT_ROW_DAYS.execution_records_days)),
      element(document, "dt", "", "Storage notice to each person"),
      element(document, "dd", "", stepText(payload.person_step_gb)),
      element(document, "dt", "", "Storage notice for team data"),
      element(document, "dd", "", stepText(payload.team_step_gb ?? 5)),
      element(document, "dt", "", "Warn administrators"),
      element(document, "dd", "", `At ${Number(payload.nearing_limit_percent)}% full`),
      element(document, "dt", "", "Report a problem"),
      element(document, "dd", "", `At ${Number(payload.nearly_full_percent)}% full`),
    );
    return [rows, element(document, "p", "settings-subsection-copy", FILE_RETENTION_ADMIN_ONLY)];
  }

  function form(payload) {
    const max = Number(payload.max_days) || DEFAULT_MAX_DAYS;
    const maxStep = Number(payload.max_step_gb) || DEFAULT_MAX_STEP_GB;
    const node = element(document, "form", "file-retention-form");
    node.setAttribute("aria-label", "File retention");
    const uploads = daysInput(document, payload.upload_days, max);
    const scratch = daysInput(document, payload.scratch_days, max);
    const outputs = daysInput(document, payload.output_days, max);
    const quietRuns = daysInput(document, payload.quiet_scheduled_runs_days ?? DEFAULT_ROW_DAYS.quiet_scheduled_runs_days, max);
    const auditHistory = daysInput(document, payload.audit_history_days ?? DEFAULT_ROW_DAYS.audit_history_days, max);
    const activityEvents = daysInput(document, payload.activity_events_days ?? DEFAULT_ROW_DAYS.activity_events_days, max);
    const scheduleReceipts = daysInput(document, payload.schedule_receipts_days ?? DEFAULT_ROW_DAYS.schedule_receipts_days, max);
    const executionRecords = daysInput(document, payload.execution_records_days ?? DEFAULT_ROW_DAYS.execution_records_days, max);
    const step = warningInput(document, payload.person_step_gb, 0, maxStep);
    const teamStep = warningInput(document, payload.team_step_gb ?? 5, 0, maxStep);
    const nearing = warningInput(document, payload.nearing_limit_percent, 1, 100);
    const full = warningInput(document, payload.nearly_full_percent, 1, 100);
    const group = element(document, "div", "permission-choice-row file-retention-actions");
    const submit = element(document, "button", "button primary permission-choice-button", "Save");
    submit.type = "submit";
    group.append(submit);
    node.append(
      labeledField(document, "Days to keep chat uploads", uploads, "Files people send in any chat app."),
      labeledField(document, "Days to keep scratch files", scratch, "Applies after the next restart."),
      labeledField(document, "Days to keep saved tool outputs", outputs, SAVED_OUTPUTS_HELP),
      element(document, "p", "file-retention-group-title", ROW_RETENTION_TITLE),
      element(document, "p", "settings-subsection-copy", ROW_RETENTION_HELP),
      labeledField(document, "Days to keep quiet scheduled runs", quietRuns,
        "Silent scheduled runs that did not notify anyone. Human chats and delivered runs are always kept."),
      labeledField(document, "Days to keep audit and access history", auditHistory,
        "Access refusals, grant history, decided requests, after-action report reviews, and identity events."),
      labeledField(document, "Days to keep activity events", activityEvents,
        "Curated activity dashboard events in the activity collector database."),
      labeledField(document, "Days to keep schedule receipts", scheduleReceipts,
        "Finished schedule run receipts and ended worker start records; applies at the next hourly check without a restart or 3-day dry run. Newest finished and replay receipts stay."),
      labeledField(document, "Days to keep execution records and artifacts", executionRecords,
        "Finished execution run attempts and unreferenced execution artifacts; referenced artifacts stay."),
      element(document, "p", "file-retention-group-title", STORAGE_WARNINGS_TITLE),
      labeledField(document, "Notice to each person every (GB)", step,
        "An Inbox notice each time the data stored for them passes another step. 0 turns it off."),
      labeledField(document, "Notice to administrators for team data every (GB)", teamStep,
        "A silent Inbox notice to administrators each time team-owned data (team knowledge, memory graph, team and agents workspaces) passes another step. 0 turns it off."),
      labeledField(document, "Warn administrators at (% full)", nearing,
        "Disks and message storage. Administrators get an Inbox notice."),
      labeledField(document, "Report a problem at (% full)", full, "Above the warning level."),
      group,
    );
    node.addEventListener("submit", event => {
      if (event && typeof event.preventDefault === "function") event.preventDefault();
      if (submit.disabled) return;
      const values = {
        upload_days: parsedDays(uploads.value, max),
        scratch_days: parsedDays(scratch.value, max),
        output_days: parsedDays(outputs.value, max),
        quiet_scheduled_runs_days: parsedDays(quietRuns.value, max),
        audit_history_days: parsedDays(auditHistory.value, max),
        activity_events_days: parsedDays(activityEvents.value, max),
        schedule_receipts_days: parsedDays(scheduleReceipts.value, max),
        execution_records_days: parsedDays(executionRecords.value, max),
        person_step_gb: parsedWhole(step.value, 0, maxStep),
        team_step_gb: parsedWhole(teamStep.value, 0, maxStep),
        nearing_limit_percent: parsedWhole(nearing.value, 1, 100),
        nearly_full_percent: parsedWhole(full.value, 1, 100),
      };
      const dayControls = [
        [values.upload_days, uploads],
        [values.scratch_days, scratch],
        [values.output_days, outputs],
        [values.quiet_scheduled_runs_days, quietRuns],
        [values.audit_history_days, auditHistory],
        [values.activity_events_days, activityEvents],
        [values.schedule_receipts_days, scheduleReceipts],
        [values.execution_records_days, executionRecords],
      ];
      const wrongDays = dayControls.find(([parsed]) => parsed === null)?.[1] || null;
      if (wrongDays) {
        setStatus(`Enter a whole number of days from 0 (keep forever) to ${max}. Nothing was saved.`, true);
        wrongDays.focus();
        return;
      }
      const problem = storageWarningsProblem(values, maxStep);
      if (problem) {
        setStatus(problem, true);
        (values.person_step_gb === null ? step
          : values.team_step_gb === null ? teamStep
          : values.nearing_limit_percent === null ? nearing : full).focus();
        return;
      }
      save(values, submit, group);
    });
    return node;
  }

  function render(payload) {
    body.replaceChildren(...(payload.can_change === true ? [form(payload)] : readOnlyView(payload)));
  }

  function save(values, submit, group) {
    const version = state.version;
    const finish = client.beginAction(submit, "Saving…", group);
    setStatus("", false);
    return Promise.resolve()
      .then(() => client.send("PUT", FILE_RETENTION_API, values, SAVE_FAILED))
      .then(payload => {
        finish();
        if (version !== state.version) return;
        render(payload);
        setStatus(FILE_RETENTION_SAVED, false);
      }, error => {
        // The typed numbers stay so the person can correct and save again.
        finish();
        if (version !== state.version) return;
        setStatus(failureMessage(error, SAVE_FAILED), true);
      });
  }

  function load() {
    state.version += 1;
    const version = state.version;
    return Promise.resolve()
      .then(() => client.get(FILE_RETENTION_API, LOAD_FAILED))
      .then(payload => {
        if (version !== state.version) return;
        setStatus("", false);
        render(payload || {});
      }, error => {
        if (version !== state.version) return;
        body.replaceChildren();
        setStatus(failureMessage(error, LOAD_FAILED), true);
      });
  }

  return {
    load,
    resetStatus() { setStatus("", false); },
    /** Sign-out: forget the numbers and ignore replies to earlier reads. */
    clear() {
      state.version += 1;
      body.replaceChildren();
      setStatus("", false);
    },
  };
}
