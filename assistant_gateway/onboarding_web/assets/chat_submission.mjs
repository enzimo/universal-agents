/** Keep a draft until its destination exists. Never resolve a send from the current selection later. */
export function createChatSubmission({
  readDraft,
  context,
  createThread,
  setParallel,
  takeDraft,
  takeThreadReferences = () => [],
  onReferencesPreserved = () => {},
  send,
  preparing,
  failed,
}) {
  let pending = null;
  // Tracks the person's chosen Run concurrently position when this submission
  // created the thread, so retrying after a failed PATCH still applies it
  // before sending instead of sending with the server's default (C03).
  let pendingParallel = null;

  function clearPendingParallel(thread) {
    if (!thread || (pendingParallel && pendingParallel.thread === thread)) {
      pendingParallel = null;
    }
  }

  async function submit() {
    const origin = context();
    if (pending || !origin.authenticated) return;
    const draft = readDraft();
    if (!draft.content && !draft.hasAttachments) return;
    const attempt = {};
    const current = () => {
      const now = context();
      return pending === attempt && now.authenticated && now.generation === origin.generation;
    };
    // Slash commands keep their existing routing, including /new, and never
    // create a second empty chat. Both slash commands and "?" progress checks
    // ignore thread references and preserve any attached chips in the composer.
    const command = draft.content.startsWith("/") && !draft.hasAttachments;
    const progressQuery = draft.content.trim() === "?" && !draft.hasAttachments;
    const preserveReferences = command || progressQuery;
    pending = attempt;
    preparing(true);
    let stage = "createThread";
    try {
      // Keep the selected conversation, including its model history. Run
      // concurrently is the thread's saved setting, so the message carries
      // nothing. With no chat yet, the new chat takes the switch's position
      // before the message is sent; if saving that setting fails, retrying
      // re-applies it on the created thread before sending.
      let thread = origin.thread;
      if (pendingParallel && (pendingParallel.generation !== origin.generation || (thread && thread !== pendingParallel.thread))) {
        pendingParallel = null;
      }
      if (!command && !thread) {
        thread = await createThread();
        if (thread && current()) {
          const desired = Boolean(draft.parallel);
          if (Boolean(thread.parallelThread) !== desired) {
            pendingParallel = { thread, desired, generation: origin.generation };
          } else {
            pendingParallel = null;
          }
        }
      }
      if (
        !command
        && thread
        && pendingParallel
        && pendingParallel.thread === thread
        && pendingParallel.generation === origin.generation
        && current()
      ) {
        const desired = pendingParallel.desired;
        if (Boolean(thread.parallelThread) !== desired) {
          stage = "setParallel";
          await setParallel(thread, desired);
        }
        if (current()) pendingParallel = null;
      }
      if (!current() || (!thread && !command)) return;
      const attachments = takeDraft();
      let threadReferences = [];
      if (preserveReferences) {
        if (Number(draft.threadReferenceCount || 0) > 0) {
          onReferencesPreserved(Number(draft.threadReferenceCount || 0), command ? "command" : "progress");
        }
      } else {
        threadReferences = takeThreadReferences() || [];
      }
      send(draft.content, { thread, attachments, threadReferences });
    } catch (error) {
      if (current()) failed(error, submit, stage);
    } finally {
      if (pending === attempt) {
        pending = null;
        preparing(false);
      }
    }
  }

  return {
    submit,
    clearPendingParallel,
    isPreparing: () => Boolean(pending),
    reset() {
      pending = null;
      pendingParallel = null;
      preparing(false);
    },
  };
}
