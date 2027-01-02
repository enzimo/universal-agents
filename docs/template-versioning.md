# Template Versioning and Updates

This repository is versioned so downstream projects created from it can detect
when the template changes and selectively pull in updates without losing
project-specific edits or restoring files they removed.

## How versioning works

- **`.template-version.json`** records the current semantic version
  (`template_version`), the upstream repository URL (`template_repo`), the
  branch to track (`template_branch`), the default check cooldown
  (`check_interval_hours`, default `48`), and how every template file is
  classified.
- **`TEMPLATE_CHANGELOG.md`** records human-readable changes for each version
  (`## [X.Y.Z] - YYYY-MM-DD`).
- **`scripts/template_version.py`** is a standalone Python 3.9+ and Git helper
  (zero third-party dependencies) that checks for updates, summarizes changes,
  and applies approved updates via 3-way merge.

### File ownership tiers

Every template file belongs to one of three tiers in `.template-version.json`:

| Tier | Examples | Update behavior |
|---|---|---|
| `managed` | `scripts/*`, `tests/*`, `.githooks/*`, `.github/workflows/personal-details.yml`, `docs/*`, `TEMPLATE_CHANGELOG.md` | Updated cleanly when unmodified, or 3-way merged via `git merge-file` if edited locally. |
| `hybrid` | `AGENTS.md`, `CONTRIBUTING.md`, `.gitignore`, `.personal-details-allowlist`, `ui/DESIGN.md` | 3-way merged when a base version is available; conflicts or 2-way differences are flagged for agent and user review rather than overwritten. |
| `starter` | `README.md`, `QUICKSTART.md`, `TODO.md`, `GOTCHAS.md`, `LICENSE` | Skipped by default once a project starts; listed in the update summary only for awareness unless `--include-starter` is passed. |

### Protecting project removals and customizations

Downstream repositories may store three optional project-local fields in
`.template-version.json` (all preserved across updates):

- `template_commit`: exact upstream commit SHA last synced, used as the 3-way
  merge base when a matching `v<version>` Git tag is not present.
- `skipped_version`: a template version the user chose to skip; update prompts
  stay quiet until a newer version is published.
- `excluded_files`: template file paths this project intentionally removed or
  opted out of. `check`, `diff`, and `apply` never re-add or prompt about them
  unless `--include-excluded` is passed.

If a file existed in the previous template base and was deleted locally in the
downstream project, `apply` skips recreating it and records it in
`excluded_files` so future updates keep it removed.

## Checking for updates in downstream projects

At the start of work, agents (or contributors) run:

```sh
python3 scripts/template_version.py check
```

Behavior:
- **48-hour cache**: Check results are cached in `.git/template-version-cache.json`
  (never dirtying the working tree). Pass `--force` to bypass the cache and
  query upstream immediately.
- **Self-repo detection**: Inside the template repository itself (when `origin`
  matches `template_repo`), `check` exits cleanly with `STATUS: SELF_REPO`.
- **Offline safety & no telemetry**: Checks perform a read-only `git ls-remote`
  against `template_repo` with `GIT_TERMINAL_PROMPT=0` and a short timeout. No
  project or user data is transmitted. If offline or unreachable, `check` exits
  `0` with `STATUS: OFFLINE` so it never blocks work.

When `STATUS: UPDATE_AVAILABLE` is reported, review the summary and ask the
user how to proceed:

- **Apply updates**:
  ```sh
  python3 scripts/template_version.py diff
  python3 scripts/template_version.py apply --dry-run
  python3 scripts/template_version.py apply
  ```
  Resolve any reported merge conflicts or manual-review files with the user,
  then run verification checks (`python3 scripts/check_personal_details.py` and
  project tests) before committing.
- **Skip this version**:
  ```sh
  python3 scripts/template_version.py skip <version>
  ```
- **Defer**: Leave `.template-version.json` unchanged and decide later.

## Adopting versioning in an existing project

For repositories created from this template before versioning existed:

1. Copy `scripts/template_version.py`, `tests/test_template_version.py`,
   `docs/template-versioning.md`, and `TEMPLATE_CHANGELOG.md` from the template.
2. Add the template-update instructions to `AGENTS.md` without restoring any
   template sections the project previously removed or customized.
3. Run:
   ```sh
   python3 scripts/template_version.py adopt --version 1.0.0
   ```
   By default, `adopt` automatically records any template files absent from the
   project under `excluded_files` so future template updates will not re-add
   them. Pass `--commit <sha>` if you know the exact template commit you synced
   with.

## Publishing a new version of the template

When making changes in `agentic_project_template` itself:

1. Update `template_version` in `.template-version.json` (Semantic Versioning:
   patch for small fixes, minor for new rules/helpers, major for breaking
   layout or workflow changes). If you added or removed template files, update
   `files.managed`, `files.hybrid`, or `files.starter` accordingly.
2. Add a matching `## [X.Y.Z] - YYYY-MM-DD` section to `TEMPLATE_CHANGELOG.md`.
3. Validate consistency and run tests:
   ```sh
   python3 scripts/template_version.py validate
   python3 -m unittest discover -s tests -v
   python3 scripts/check_personal_details.py
   ```
4. Commit, push `main`, and optionally push a matching Git tag (`git tag vX.Y.Z && git push origin vX.Y.Z`)
   so downstream repos can resolve exact 3-way merge bases directly by tag.
