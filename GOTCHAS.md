# GOTCHAS

Use this file to record repo-specific lessons that should influence future work.
Do not use this file for routine TODOs, feature ideas, or generic bug history that does not produce a durable lesson.

What belongs here:
- Unanticipated side effects discovered during implementation or testing
- Cascading failures where the first visible symptom was not the root cause
- Tricky persistence, routing, recovery, or configuration interactions
- Fixes, mitigations, or verification steps that future changes should remember

Suggested entry format:
- Date (`YYYY-MM-DD`)
- Area touched
- What was observed
- Root cause
- Fix or mitigation
- Follow-up guardrail such as a test, warning, doc update, or operational check

Example entry:
- Date: 2026-03-29
- Area touched: Startup configuration loading
- What was observed: The service started successfully in unit tests but failed in live runs when an expected environment variable was missing.
- Root cause: Tests injected configuration directly, while the real startup path depended on process environment state that was never validated early.
- Fix or mitigation: Validate required environment variables during startup before wiring the application.
- Follow-up guardrail: Add an integration test that starts the service with missing configuration and asserts on the startup failure message.
