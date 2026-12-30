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

- Date: 2026-12-29
- Area touched: Stopping team services and the installation authority
- What was observed: Every stop killed both processes after the launcher's 10 seconds each, so a stop took over 20 seconds longer than needed and neither closed its NATS connection.
- Root cause: `nats-py` (2.17.0) takes fetched messages off a pull subscription's queue without marking them done. `nc.drain()` waits up to 30 seconds for the queue of every subscription the connection still has. The two dead-letter watches never gave up theirs, and left another behind after each failed pull.
- Fix or mitigation: A watch ends its pull subscription when it stops or before it binds again (`custom_transport.protocol1.dead_letters.end_pull_subscription`); `PullRunner` already did.
- Follow-up guardrail: `tests/test_dead_letter_watch_stop.py` runs both watches against a real nats-server and times the close. Whoever calls `pull_subscribe_bind` must unsubscribe before the connection closes.
