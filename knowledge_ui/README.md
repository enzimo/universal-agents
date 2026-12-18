# Knowledge Workspace Frontend (`knowledge_ui/`)

Source package for Universal Agents' standalone editorial Knowledge workspace
served at `/knowledge` (with static assets under `/knowledge-assets/`).

## Single build command

After editing any file under `knowledge_ui/` or any of the shared classic-view
modules it compiles (`assistant_gateway/onboarding_web/assets/settings_support.mjs`,
`knowledge_page.mjs`, `knowledge_render.mjs`, `knowledge_navigation.mjs`),
rebuild the committed static bundle and refresh `knowledge_ui/bundle-manifest.json`
with one command:

```bash
npm --prefix knowledge_ui run build
```

This runs `vite build` (emitting `assistant_gateway/onboarding_web/assets/knowledge_app/`
including woff2-only KaTeX fonts, lazy-loaded Mermaid chunks, and
`THIRD_PARTY_LICENSES.txt`) and writes `knowledge_ui/bundle-manifest.json` from
the compiled module graph.

Keep `knowledge_ui/node_modules/` uncommitted; commit only source files,
`knowledge_ui/package-lock.json`, `knowledge_ui/bundle-manifest.json`, and the
compiled output under `assistant_gateway/onboarding_web/assets/knowledge_app/`.

## Verification commands

- Install locked dependencies:
  ```bash
  npm --prefix knowledge_ui ci --no-audit --no-fund
  ```
- Run Knowledge UI unit and jsdom editor tests:
  ```bash
  node --test knowledge_ui/tests/*.test.mjs
  ```
- Verify the committed bundle matches current source files and lockfile:
  ```bash
  python3 scripts/check_knowledge_bundle.py
  ```
- Run the gateway route, asset allowlist, health, export, and freshness tests:
  ```bash
  .venv/bin/pytest tests/test_gateway_knowledge_workspace.py -q
  ```
- Run the real Chromium browser probe (requires Node Playwright and Chromium
  reachable via `NODE_PATH` or installed locally). Pytest serves the committed
  bundle from the test-only fixture `tests/knowledge_browser_fixture.py` and runs
  `tests/knowledge_workspace_browser_probe.mjs` against it:
  ```bash
  RUN_CHROMIUM_TESTS=1 .venv/bin/pytest tests/test_knowledge_workspace_browser.py -q
  ```
- Run the personal-details scan before committing:
  ```bash
  python3 scripts/check_personal_details.py
  ```
