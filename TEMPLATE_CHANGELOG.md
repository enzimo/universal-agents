# Template Changelog

All notable changes to the project template are recorded in this file.
Versions follow [Semantic Versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`).

## [1.1.1] - 2026-12-23

### Fixed
- Stray backslash in the `plans` folder name in `AGENTS.md`.

## [1.1.0] - 2026-12-23

### Added
- "Debugging strategy" section in `AGENTS.md`: reproduce the exact issue before
  fixing it, then report the root cause and the fix.
- Apache 2.0 `LICENSE`. It is a `starter` file, so template updates do not add
  it to existing projects or replace the license they chose.

## [1.0.0] - 2026-12-19

### Added
- Template versioning manifest (`.template-version.json`) classifying tracked
  files as `managed`, `hybrid`, or `starter`, with support for project-specific
  `excluded_files`, `skipped_version`, and `template_commit` sync tracking.
- Template update checker and 3-way merge helper (`scripts/template_version.py`)
  with a 48-hour local check cache (`--force` to check immediately), self-repo
  detection, offline fail-open behavior, and `check`, `diff`, `apply`, `skip`,
  `adopt`, and `validate` commands.
- Documentation for publishing template releases and syncing downstream
  projects (`docs/template-versioning.md`), plus agent update-check workflow
  instructions in `AGENTS.md` and `CONTRIBUTING.md`.
- Unit and local Git integration tests (`tests/test_template_version.py`).
