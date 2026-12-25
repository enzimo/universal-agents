# Upgrading

Install the new version over the old one. Your settings, people, access,
memory, knowledge, schedules and history stay where they are.

## Which versions upgrade in place

A release upgrades an instance in place from earlier releases of its own
minor version and of the previous one: **0.11.x opens what 0.10.x saved**.
Upgrades only go forward. Going back to an earlier release is not supported,
because it may not read what a newer one saved.

- **From 0.9.x or earlier:** upgrade to `0.10.0` first (following the 0.10
  upgrade notes so all one-time 0.9-to-0.10 conversions complete), then
  upgrade from `0.10.0` to `0.11.x`. Starting `0.11.x` directly on a `0.9.x`
  or earlier data folder stops before modifying any settings or databases and
  shows an upgrade-order warning on the Web Chat login splash screen.
  Alternatively, move the team to a fresh instance with the [team transfer](team-transfer.md).
  In unattended orchestrators or CI where you want startup to exit immediately
  with code 2 instead of keeping the splash screen open, set
  `TEAM_FAIL_FAST_ON_UNSUPPORTED_UPGRADE=1` in the launcher's own process
  environment (for Docker, the service's `environment:` entry or `docker run -e`,
  not `team.env`); note that a container with an automatic restart policy such
  as `restart: unless-stopped` will then restart repeatedly.
- **From 0.10.x to 0.11.x — automatic startup upgrades:**
  - **Activity collector agent query token:** on first start after upgrading,
    the launcher ensures `ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN` is set in
    `team.env` (when using an editable env file) so agents can query the
    activity collector. If your instance uses external or read-only secrets,
    startup logs the exact `generate_internal_credentials.py` command to add
    the missing token without blocking launch.
  - **Retired legacy SSE MCP connections:** legacy MCP SSE transport (`sse` /
    `legacy_sse`) was removed in favor of Streamable HTTP (`streamable_http`).
    Configuration upgrade removes the retired `mcp.legacy_sse` settings block
    automatically, and before services start the launcher moves any saved
    legacy-SSE connection records into
    `runtime/mcp-connections/retired-legacy-sse/`, logs a warning for each
    archived record, and sends administrators an Access Inbox notice explaining
    what moved and how to reconnect over Streamable HTTP or stdio.
- **Room for the message streams:** the included NATS server gives its streams
  three quarters of the disk's free space plus three quarters of what its
  stored messages take, measured at each start, so keep about 3 GiB free on the
  instance's disk for each team (messages it already stores count toward that).
  When the room is not there, startup stops before anything is served and names
  the stream, the limit it asked for, and the `transport.queues.max_bytes`
  entry ([Storage notices](configuration.md#storage-notices)). Free disk space
  or lower that limit, then start again. If the server already started with too
  little room, the [Status page](features.md#status-page) warns administrators
  with one Inbox notice; free space and restart the whole instance (the
  container, or `ua start` — a team-wide restart is not enough).
- **External NATS server:** keep using operator mode with `tls://` for
  non-loopback addresses and NATS Server 2.15.1 or later
  ([Surviving a power loss](configuration.md#surviving-a-power-loss),
  [Message host trust](docker.md#message-host-trust), and
  [Message Broker](configuration.md#message-broker)). Shared `NATS_USER`,
  `NATS_PASSWORD`, `NATS_CREDENTIALS_FILE`, and retired signing-key variables
  are refused at startup.
- **PostgreSQL:** an instance that keeps its data in PostgreSQL runs the same
  store upgrades on open and is covered by the `0.10-postgres.sql` schema
  upgrade check. Back up the database before upgrading.

## Before you upgrade

1. **Read the release notes of every release you skip**, starting with
   **Breaking Changes**. Each entry there says what changes and what to do
   first. The desktop app shows these notes and asks you to confirm before it
   switches versions.
2. **Finish or stop work in progress** when the notes ask you to.
3. **Back up the data folder**: the one you installed with (`--data-dir`),
   `~/.universal-agents/data` by default. If the instance keeps its data in
   PostgreSQL, back up that database too.

## Upgrade

- **Desktop app:** open **Updates**, read the notes, confirm and choose
  **Switch and restart**.
- **Installer:** download the new version's `install.sh` as the
  [Quickstart](quickstart.md) shows, then run it with every option you first
  installed with (such as `--data-dir`, `--container-name`, `--bind-host`,
  `--web-port`, `--broker-port` or `--public-origin`), the new version's
  `--image`, and `--replace`. The installer does not remember earlier options:
  without `--data-dir` it uses `~/.universal-agents/data`, so an instance kept
  in another folder would start empty, as a new install, on the default one.
  Your data stays in its folder; run the command again with its options. If
  you installed with the HTML setup guide, enter the same choices there to get
  your command.
- **Other Docker setups:** start the new image with the same data folder and
  configuration.

On its first start, the new version adds any new columns its tables need and
logs each addition (`event=storage_column_added`). If your
`instance_config.yaml` or `config.yaml` is from an older format, the launcher
upgrades it automatically; services you start yourself offer to upgrade it or
name the `assistant_cli.py migrate-config` command. If something from the old
version cannot carry over, startup stops with instructions on what to do.

Topic tags are limited to 64 characters after normalization. Existing longer
tags stay stored but are left out of lists, and the team logs a warning. New
oversized tags are refused, and each tagging command accepts at most 20 tags.

## Moving to another machine

To move a team to another machine, or to a fresh instance, use the
[team transfer](team-transfer.md).
