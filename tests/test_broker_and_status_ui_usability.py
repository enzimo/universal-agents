"""How the broker's own pages, the Status findings and the workflow page read and behave for a person.

The pages: ``/auth model`` and ``/auth model me`` (``secure_tool_broker.model_key_page``),
``/upgrade`` (``team_export_page``), the X sign-in and the team's X app
(``x_sign_in``), a declined page (``page_decline``), and what they share
(``sign_in_pages``). Covered:

* a result or a failure is shown at the top of the form it came from, as an
  alert, in plain words, with what was typed kept and every secret left out;
* a destructive button is named for what it removes and asks once more; every
  form shows that it is running and cannot be sent twice; a page's own check
  stops a submission that cannot work (``tests/broker_page_scripts.test.mjs``
  runs the pages' real scripts);
* a long page says where its parts are and what needs attention at a glance,
  each state as a word, and its tables keep their meaning when a phone shows
  each row as a block;
* hints belong to their fields, keyboard focus is visible, motion stops when
  asked, and the colours the pages add meet WCAG AA in both colour modes;
* nothing a page's script does sends, stores or logs what a person types, the
  pages' security headers are unchanged, and everything shown is escaped;
* Status findings and the workflow page's refusals count in words (never
  ``person(s)``) and say what to do next.
"""

from __future__ import annotations

import html
import json
import logging
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

from access_control.caller_tokens import CALLER_OPERATOR
from assistant_gateway import status_page
from assistant_gateway.access_workflows_page import GatewayAccessWorkflowPage
from assistant_gateway.application.access_workflows import WorkflowDecisionsV2, WorkflowPageRefused
from custom_messages.contracts.access_v2 import PersonStanding
from custom_messages.contracts.model_keys_v1 import ModelEndpointStatusV1, ModelKeyEndpointUseV1, StoredKeyState
from custom_messages.contracts.person_settings_v1 import PersonModelProfileV1, PersonSettingsV1
from custom_messages.endpoints import EndpointKind
from secure_tool_broker import model_key_page, page_view, sign_in_pages, team_export_page, x_sign_in
from secure_tool_broker.auth_flows import BrokerAuthSession
from secure_tool_broker.auth_pages import BROKER_AUTH_THEME
from secure_tool_broker.model_keys import StoredModelKey
from secure_tool_broker.page_decline import declined_page
from secure_tool_broker.service import SecureToolBrokerService
from secure_tools.providers import ToolResult
from tests.broker_access_support import BROKER_ROOT, TEST_TEAM, caller_headers, gateway_headers, open_gate
from ua_kernel.broker_defaults import TEAM_EXPORT_PASSPHRASE_ROUTE, TEAM_EXPORT_RESULT_ROUTE
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.transfer.crypto import MIN_PASSPHRASE_CHARS
from ua_kernel.transfer.export_requests import (
    EXPORT_PAGE_EXPORTING,
    EXPORT_REQUESTS_BY_SUPERVISOR,
    EXPORT_REQUESTS_ENV,
    take_export_request,
)

NOW = datetime(2026, 12, 1, 9, 30, tzinfo=timezone.utc)
LOGGER = logging.getLogger(__name__)
PASSPHRASE = "correct horse battery staple"
SECRET = "s3cret-canary-value-0007"
# What a hostile value must never become on a page.
MARKUP = '<img src=x onerror="alert(1)">'
SCRIPT_TESTS = Path(__file__).with_name("broker_page_scripts.test.mjs")


def _session(provider: str, method: str, *, roles: tuple[str, ...] = ("admin",), state: dict | None = None) -> BrokerAuthSession:
    return BrokerAuthSession(
        provider=provider,
        method=method,
        created_at=NOW,
        expires_at=NOW + timedelta(hours=1),
        owner_canonical_user_id="usr_admin",
        owner_team_id=TEST_TEAM,
        owner_roles=roles,
        state=state or {},
    )


def _script_body(markup: str) -> str:
    """The JavaScript inside a page piece's ``<script>`` elements."""

    return "\n".join(re.findall(r"<script>(.*?)</script>", markup, flags=re.S))


def _main(page: str) -> str:
    """What the page shows, without the scripts and styles after it."""

    return page.split("<main>", 1)[1].split("</main>", 1)[0]


def _part(page: str, part_id: str) -> str:
    """What the page shows from the element with ``part_id`` on: where a form's own result and fields are."""

    shown = _main(page)
    assert f'id="{part_id}"' in shown, part_id
    return shown.split(f'id="{part_id}"', 1)[1]


# -- the scripts the pages send -------------------------------------------------------------------

PAGE_SCRIPTS = {
    "shared": sign_in_pages.FORM_FEEDBACK_SCRIPT,
    "passphrase": team_export_page._PASSPHRASE_SCRIPT,
    "pasted_address": x_sign_in._PASTED_ADDRESS_SCRIPT,
    "model_key": model_key_page._PRESET_SCRIPT,
    "export_wait": team_export_page._WAIT_SCRIPT,
    "sign_in_wait": sign_in_pages.sign_in_wait_script(),
}
# The scripts that handle what a person types; the two waiting scripts only ask the page's own status route.
TYPING_SCRIPTS = ("shared", "passphrase", "pasted_address", "model_key")


@pytest.mark.parametrize("name", sorted(PAGE_SCRIPTS))
def test_each_page_script_is_valid_javascript(name: str, tmp_path: Path) -> None:
    source = tmp_path / f"{name}.js"
    source.write_text(_script_body(PAGE_SCRIPTS[name]), encoding="utf-8")
    assert source.stat().st_size > 0

    checked = subprocess.run(
        ["rtk", "proxy", "node", "--check", str(source)], capture_output=True, text=True, check=False
    )

    assert checked.returncode == 0, checked.stdout + checked.stderr


def test_the_page_scripts_behave_as_a_person_expects(tmp_path: Path) -> None:
    """Confirm once more, busy forms, the page's own checks and the waiting pages (``broker_page_scripts.test.mjs``)."""

    scripts = tmp_path / "scripts.json"
    scripts.write_text(
        json.dumps(
            {
                **{name: _script_body(markup) for name, markup in PAGE_SCRIPTS.items()},
                "busy_label": sign_in_pages.BUSY_LABEL,
                "passphrases_differ_message": team_export_page.PASSPHRASES_DIFFER_MESSAGE,
                "exporting_status": EXPORT_PAGE_EXPORTING,
            }
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            "rtk", "proxy", "env", f"UA_BROKER_PAGE_SCRIPTS={scripts}",
            "node", "--test", "--test-reporter=tap", str(SCRIPT_TESTS),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    # Without the scripts the JavaScript tests skip themselves; a skipped run must not read as a pass.
    assert re.search(r"^# skipped 0$", result.stdout, flags=re.M), result.stdout
    assert re.search(r"^# pass [1-9]\d*$", result.stdout, flags=re.M), result.stdout


@pytest.mark.parametrize("name", TYPING_SCRIPTS)
def test_no_script_that_handles_typed_values_sends_stores_or_logs_them(name: str) -> None:
    source = _script_body(PAGE_SCRIPTS[name])

    for way_out in (
        "fetch(", "XMLHttpRequest", "sendBeacon", "WebSocket", "postMessage", "localStorage", "sessionStorage",
        "document.cookie", "console.", "innerHTML", "window.open", "location.href",
    ):
        assert way_out not in source, f"{name}: {way_out}"


def test_a_page_without_a_masked_field_still_has_no_text_of_one() -> None:
    """Pages prove they ask for no secret by not containing the text of a masked field (a rebuilt export page)."""

    assert 'type="password"' not in sign_in_pages.page_extras()


def test_a_pages_own_check_runs_before_the_shared_form_script() -> None:
    """A form's listeners run in the order they were added, so a check that stops a submission comes first."""

    extras = sign_in_pages.page_extras("<script>/* the page's check */</script>")

    assert extras.index(sign_in_pages.PAGE_USABILITY_STYLE) == 0
    assert extras.index("the page's check") < extras.index(_script_body(sign_in_pages.FORM_FEEDBACK_SCRIPT))


# -- the style the pages add ----------------------------------------------------------------------


def _hex(color: str) -> tuple[float, float, float]:
    return tuple(int(color[index : index + 2], 16) / 255 for index in (1, 3, 5))  # type: ignore[return-value]


def _over(color: tuple[float, float, float], alpha: float, background: tuple[float, float, float]) -> tuple[float, ...]:
    return tuple(alpha * top + (1 - alpha) * below for top, below in zip(color, background, strict=True))


def _contrast(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    """The WCAG 2 contrast ratio of two sRGB colours."""

    def luminance(color: tuple[float, ...]) -> float:
        linear = [part / 12.92 if part <= 0.03928 else ((part + 0.055) / 1.055) ** 2.4 for part in color]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    lighter, darker = sorted((luminance(first), luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def _variable(style: str, name: str, mode: int) -> str:
    """The value of a CSS variable: ``mode`` 0 is the light block, 1 the dark one."""

    return re.findall(rf"{re.escape(name)}:\s*([^;]+);", style)[mode].strip()


def _rgba(value: str) -> tuple[tuple[float, float, float], float]:
    red, green, blue, alpha = (float(part) for part in re.fullmatch(r"rgba\(([^)]+)\)", value).group(1).split(","))
    return (red / 255, green / 255, blue / 255), alpha


WHITE = (1.0, 1.0, 1.0)


@pytest.mark.parametrize(("mode", "name"), [(0, "light"), (1, "dark")])
def test_the_colours_the_pages_add_meet_wcag_aa_in_both_colour_modes(mode: int, name: str) -> None:
    style = sign_in_pages.PAGE_USABILITY_STYLE
    page = WHITE if mode == 0 else _hex(_variable(BROKER_AUTH_THEME, "--bg", 1))

    # A destructive button: white text on the theme's danger colour.
    assert "button.danger-action" in style and "color: #ffffff" in style
    assert _contrast(WHITE, _hex(_variable(BROKER_AUTH_THEME, "--danger", mode))) >= 4.5, name
    # A warning chip: its text on its own tint over the page.
    tint, alpha = _rgba(_variable(style, "--warn-low", mode))
    assert _contrast(_hex(_variable(style, "--warn-text", mode)), _over(tint, alpha, page)) >= 4.5, name
    # A problem chip uses the theme's own danger text on its danger tint.
    tint, alpha = _rgba(_variable(BROKER_AUTH_THEME, "--danger-low", mode))
    assert _contrast(_hex(_variable(BROKER_AUTH_THEME, "--danger-text", mode)), _over(tint, alpha, page)) >= 4.5, name
    # The focus ring is not text: 3:1 against the page is the rule for it.
    assert _contrast(_hex(_variable(style, "--focus-ring", mode)), page) >= 3, name


def test_the_style_keeps_the_keyboard_visible_motion_optional_and_disabled_buttons_readable() -> None:
    style = sign_in_pages.PAGE_USABILITY_STYLE

    focus_rule = style.split("[tabindex=\"-1\"]:focus-visible {", 1)[1].split("}", 1)[0]
    assert "outline: 3px solid var(--focus-ring)" in focus_rule
    for focusable in ("a:focus-visible", "button:focus-visible", ".secret-toggle:focus-visible", "summary:focus-visible"):
        assert focusable in style, focusable
    # The busy ring stands still for a person who asked for less motion.
    reduced = style.split("@media (prefers-reduced-motion: reduce) {", 1)[1].split("}", 2)
    assert "animation: none" in reduced[0] + reduced[1]
    # A disabled button is outlined with readable text; lowering its opacity would fade the label (ui/DESIGN.md).
    assert "button:disabled {" in style and "opacity" not in style
    # A button marked hidden stays hidden although the theme lays buttons out itself.
    assert "[hidden] { display: none !important; }" in style
    # Touch screens get room for a finger; a phone shows a table row as a block with its column names.
    assert "@media (pointer: coarse)" in style and "min-height: 2.75rem" in style
    assert "@media (max-width: 40rem)" in style and "content: attr(data-label)" in style


# -- a field another module renders ---------------------------------------------------------------


def test_a_hint_is_tied_to_the_first_input_with_its_value_escaped() -> None:
    field = '<div class="secret-input-row"><input id="key" name="key" type="password"><button type="button"></button></div>'

    changed = sign_in_pages.input_with_attributes(field, {"aria-describedby": "key-hint", "data-note": MARKUP})

    assert changed.startswith(
        '<div class="secret-input-row"><input aria-describedby="key-hint" data-note="&lt;img src=x onerror=&quot;'
    )
    assert MARKUP not in changed and changed.count("aria-describedby") == 1
    assert changed.endswith('id="key" name="key" type="password"><button type="button"></button></div>')


@pytest.mark.parametrize(
    ("field", "attributes"),
    [("<p>no field here</p>", {"minlength": "12"}), ('<input id="a">', {'x" onfocus="alert(1)': "1"})],
)
def test_a_field_without_an_input_or_a_name_that_is_not_one_is_refused(field: str, attributes: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        sign_in_pages.input_with_attributes(field, attributes)


def test_counts_are_written_as_words() -> None:
    assert sign_in_pages.count_words(1, "endpoint") == "1 endpoint"
    assert sign_in_pages.count_words(3, "endpoint") == "3 endpoints"
    assert sign_in_pages.count_words(2, "person", "people") == "2 people"


# -- /auth model ----------------------------------------------------------------------------------


@pytest.fixture
def model_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh file-backed key store, and no people store (the roles signed into the page decide)."""

    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_MODE", "files")
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIALS_DIR", str(tmp_path / "broker_credentials"))
    for cached in (model_key_page.team_model_key_store, model_key_page.person_model_key_store, model_key_page.model_key_reports):
        cached.cache_clear()
    monkeypatch.setattr(model_key_page, "_PEOPLE", [])
    monkeypatch.setattr(model_key_page, "_SETTINGS", [])


def _use(base_url: str, label: str = "Team model endpoint", model: str = "openai/gpt-6-luna") -> ModelKeyEndpointUseV1:
    return ModelKeyEndpointUseV1(base_url=base_url, kind=EndpointKind.OPENAI_COMPATIBLE, model_id=model, label=label)


def _stored_key(address: str, *, key: str = SECRET) -> StoredModelKey:
    return StoredModelKey(
        address=address, kind=EndpointKind.OPENAI_COMPATIBLE, key=key, saved_at=NOW, saved_by_person_id="usr_admin",
        tested_model_id="openai/gpt-6-luna", base_url=f"{address}/v1",
    )


def _team_page(uses: list[ModelKeyEndpointUseV1], state: dict | None = None) -> str:
    session = _session("model", "team", state={"endpoint_uses": [use.model_dump(mode="json") for use in uses], **(state or {})})
    return model_key_page.ModelKeyFlow().render(session)


def test_the_team_keys_page_says_at_a_glance_what_needs_a_key_and_where_to_save_it(model_keys) -> None:
    model_key_page.team_model_key_store(TEST_TEAM).save(_stored_key("https://ready.example.test"))

    page = _team_page([_use("https://ready.example.test/v1"), _use("https://waiting.example.test/v1", "Embeddings")])

    # Where the parts are, on a page that is several screens long.
    assert (
        '<nav class="page-jump" aria-label="On this page"><span class="page-jump-label">On this page:</span>'
        '<a href="#endpoints">Endpoints</a><a href="#key-form">Save a Key</a></nav>'
    ) in page
    # The table in one line, with the way to fix it.
    assert (
        '<p class="part-summary">1 of 2 endpoints needs a key or a new key. Save one under '
        '<a href="#key-form">Save a Key</a>.</p>'
    ) in page
    # Each state is a word; the colour class only repeats it.
    assert '<span class="state-chip state-ok">Stored</span><span class="state-detail">saved on 2026-12-01' in page
    assert '<span class="state-chip state-problem">No key stored</span>' in page
    assert "Agents cannot call this endpoint until a key is saved here." in page
    assert SECRET not in page


def test_a_page_where_nothing_waits_says_so_instead_of_leaving_it_to_be_worked_out(model_keys) -> None:
    model_key_page.team_model_key_store(TEST_TEAM).save(_stored_key("https://ready.example.test"))

    page = _team_page([_use("https://ready.example.test/v1")])

    assert '<p class="part-summary">1 endpoint. None is waiting for a key.</p>' in page


def test_a_rejected_or_overridden_key_is_said_in_words_beside_the_stored_key(model_keys) -> None:
    status = ModelEndpointStatusV1.model_validate(
        {
            "address": "https://ready.example.test", "kind": "openai_compatible", "state": "stored",
            "saved_at": NOW.isoformat(),
            "sources": [{"caller": "manager", "source": "environment", "env_var": "LITELLM_API_KEY", "reported_at": NOW.isoformat()}],
            "last_rejection": {"caller": "manager", "source": "stored", "status_code": 401, "rejected_at": NOW.isoformat()},
        }
    )
    uses = [_use("https://ready.example.test/v1")]

    row = model_key_page._endpoint_row("https://ready.example.test", uses, status)

    assert (
        '<span class="state-chip state-ok">Stored</span><span class="state-chip state-problem">Rejected</span>'
        '<span class="state-chip state-warning">Overridden</span>'
    ) in row
    assert model_key_page._needs_a_key(status, uses), "a rejected key counts as waiting for a new one"
    # A key an environment variable gives is not waiting, although none is stored.
    from_environment = status.model_copy(update={"state": StoredKeyState.MISSING, "last_rejection": None, "saved_at": None})
    assert not model_key_page._needs_a_key(from_environment, uses)
    assert '<span class="state-chip">No key stored</span>' in model_key_page._endpoint_row(
        "https://ready.example.test", uses, from_environment
    )


def test_the_tables_keep_their_meaning_when_a_phone_shows_each_row_as_a_block(model_keys) -> None:
    model_key_page.team_model_key_store(TEST_TEAM).save(_stored_key("https://ready.example.test"))

    page = _team_page([_use("https://ready.example.test/v1")])

    assert '<table class="stack-table" role="table" aria-label="Endpoints and their keys">' in page
    assert (
        '<thead role="rowgroup"><tr role="row"><th scope="col" role="columnheader">Address</th>'
        '<th scope="col" role="columnheader">Used for</th><th scope="col" role="columnheader">Key</th>'
        '<th scope="col" role="columnheader">Notes</th>'
        '<th scope="col" role="columnheader"><span class="visually-hidden">Actions</span></th></tr></thead>'
    ) in page
    assert '<tr role="row"><th scope="row" role="rowheader">ready.example.test</th><td role="cell" data-label="Used for">' in page
    for column in ("Key", "Notes", "Actions"):
        assert f'<td role="cell" data-label="{column}">' in page
    assert "<th></th>" not in _main(page) and "<td>" not in _main(page)


def test_removing_a_key_names_the_address_and_asks_once_more(model_keys) -> None:
    model_key_page.team_model_key_store(TEST_TEAM).save(_stored_key("https://ready.example.test"))

    page = _team_page([_use("https://ready.example.test/v1")])

    assert (
        '<form method="post" action="#endpoints"><input type="hidden" name="form_id" value="endpoints">'
        '<input type="hidden" name="action" value="remove">'
        '<input type="hidden" name="base_url" value="https://ready.example.test">'
        '<button type="submit" class="danger-action" aria-label="Remove the key for ready.example.test" '
        'data-confirm-label="Confirm Remove" data-busy-label="Removing…">Remove</button></form>'
    ) in page


def test_the_key_form_ties_each_hint_to_its_field_and_names_what_its_button_does(model_keys) -> None:
    page = _part(_team_page([_use("https://waiting.example.test/v1")]), "key-form")

    assert '<p id="key-form-hint">' in page and 'aria-describedby="key-form-hint" data-model-key-field="base-url"' in page
    assert 'aria-describedby="key-model-hint" data-model-key-field="model">' in page and 'id="key-model-hint"' in page
    key = re.search(r"<input[^>]*\bid=\"key-key\"[^>]*>", page).group(0)
    assert 'aria-describedby="key-key-hint"' in key and 'type="password"' in key and 'value=""' in key
    assert 'id="key-key-hint">Paste the key as the provider shows it' in page
    assert 'aria-controls="key-key" aria-pressed="false"' in page, "the masked key keeps its reveal button"
    assert '<button type="submit" data-busy-label="Testing…">Test and Save</button>' in page
    assert '<p class="status" role="status" aria-live="polite" data-form-progress data-model-key-progress hidden>' in page


def test_a_failed_save_keeps_what_was_typed_including_needs_no_key_and_never_the_key(model_keys) -> None:
    session = _session("model", "team", state={"endpoint_uses": []})
    flow = model_key_page.ModelKeyFlow()

    # No model to test with: refused before any request is made.
    flow.submit(
        session,
        {
            "form_id": "key-form", "action": "save", "preset": "new", "kind": "openai_compatible",
            "base_url": "https://local.example.test/v1", "model": "", "no_key": "1", "key": SECRET,
        },
        LOGGER,
    )
    page = _part(flow.render(session), "key-form")

    assert page.startswith('><h2>Save a Key</h2><p class="status status-error" role="alert">Enter the model to test the key with.</p>')
    assert 'value="https://local.example.test/v1"' in page
    assert '<input type="checkbox" name="no_key" value="1" data-model-key-no-key checked>' in page
    assert SECRET not in flow.render(session)

    # Typed without the box: it comes back unticked.
    flow.submit(session, {"form_id": "key-form", "action": "save", "base_url": "https://local.example.test/v1", "model": ""}, LOGGER)
    assert '<input type="checkbox" name="no_key" value="1" data-model-key-no-key>' in flow.render(session)


def test_what_the_gateway_names_an_endpoint_is_shown_as_text(model_keys) -> None:
    page = _team_page([_use("https://waiting.example.test/v1", label=MARKUP, model='m"><script>alert(2)</script>')])

    assert MARKUP not in page and "<script>alert(2)</script>" not in page
    assert html.escape(MARKUP) in page


def test_a_persons_own_page_links_only_to_the_parts_it_has(model_keys) -> None:
    flow = model_key_page.PersonalModelKeyFlow()
    session = _session("model", "me", roles=("member",), state={"endpoint_uses": []})

    without_keys = flow.render(session)
    model_key_page.person_model_key_store("usr_admin").save(_stored_key("https://mine.example.test"))
    with_keys = flow.render(session)

    assert '<a href="#your-model">Your Model</a><a href="#key-form">Save Your Model or Key</a></nav>' in without_keys
    assert '<a href="#your-model">Your Model</a><a href="#endpoints">Keys</a><a href="#key-form">' in with_keys
    assert '<table class="stack-table" role="table" aria-label="Keys for your work">' in with_keys
    assert '<span class="state-chip state-ok">Yours</span>' in with_keys
    assert 'aria-label="Remove the key for mine.example.test" data-confirm-label="Confirm Remove"' in with_keys
    assert SECRET not in with_keys


def test_stopping_your_own_model_asks_once_more() -> None:
    record = PersonSettingsV1(
        team_id=TEST_TEAM,
        person_id="usr_admin",
        own_model=PersonModelProfileV1(
            kind=EndpointKind.OPENAI_COMPATIBLE, base_url="https://mine.example.test/v1", model_id="mine/model", tested_at_utc=NOW
        ),
        changed_at_utc=NOW,
    )

    panel = model_key_page._own_model_panel(_session("model", "me"), record)

    assert (
        '<button type="submit" class="secondary-action" data-confirm-label="Confirm: Stop Using My Model" '
        'data-busy-label="Removing…">Stop Using My Model</button>'
    ) in panel


# -- /upgrade -------------------------------------------------------------------------------------


@pytest.fixture
def launched_team(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> InstanceLayout:
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(tmp_path))
    monkeypatch.setenv(EXPORT_REQUESTS_ENV, EXPORT_REQUESTS_BY_SUPERVISOR)
    return InstanceLayout.at(tmp_path)


@pytest_asyncio.fixture
async def broker(launched_team: InstanceLayout) -> TestClient:
    app = SecureToolBrokerService(token=BROKER_ROOT, access_gate=open_gate()).build_app()
    client = TestClient(TestServer(app))
    await client.start_server()
    yield client
    await client.close()


async def _export_page(client: TestClient) -> str:
    created = await client.post(
        "/v1/auth/team/sessions",
        headers=gateway_headers(),
        json={
            "context": {"canonical_user_id": "usr_owner", "principal_type": "user", "team_id": TEST_TEAM, "person_roles": ["owner"]},
            "method": "export",
        },
    )
    assert created.status == 200, await created.text()
    return "/" + (await created.json())["login_url"].split("/", 3)[3]


@pytest.mark.asyncio
async def test_the_export_form_shows_its_steps_its_rules_and_keeps_the_brokers_headers(broker: TestClient) -> None:
    response = await broker.get(await _export_page(broker))
    page = await response.text()

    # The same protection as before: nobody frames a full page, and its address is never sent on.
    assert response.headers["Content-Security-Policy"] == "frame-ancestors 'none'"
    assert response.headers["X-Frame-Options"] == "DENY" and response.headers["Referrer-Policy"] == "no-referrer"
    assert page_view.full_page_headers() == {
        "Content-Security-Policy": "frame-ancestors 'none'", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
    }
    assert page_view.card_view_headers("https://chat.example.test") == {
        "Content-Security-Policy": (
            "frame-ancestors https://chat.example.test; "
            "sandbox allow-scripts allow-forms allow-popups allow-popups-to-escape-sandbox"
        ),
        "Referrer-Policy": "no-referrer",
    }

    # Where the person is in the export.
    assert (
        '<ol class="flow-steps" aria-label="Steps of the export"><li aria-current="step">Choose a Passphrase</li>'
        "<li>Write the File</li><li>Move the File</li></ol>"
    ) in page
    # The long list is one press away instead of between the person and the form.
    parts = re.search(r"<details><summary>What the File Holds \((\d+) Parts\)</summary><ul>(.*?)</ul></details>", page, flags=re.S)
    assert parts is not None and int(parts.group(1)) == parts.group(2).count("<li>") > 1

    form = _part(page, "export-form")
    first = re.search(r"<input[^>]*\bid=\"passphrase\"[^>]*>", form).group(0)
    again = re.search(r"<input[^>]*\bid=\"passphrase_again\"[^>]*>", form).group(0)
    assert f'minlength="{MIN_PASSPHRASE_CHARS}"' in first and "required" in first and 'type="password"' in first
    assert 'aria-describedby="passphrase-hint passphrase-length"' in first and 'aria-describedby="passphrase-match"' in again
    assert "maxlength" not in first + again, "a pasted passphrase is never cut short without a word"
    assert f'<p class="field-hint" id="passphrase-hint">At least {MIN_PASSPHRASE_CHARS} characters; spaces count.</p>' in form
    for note in ("passphrase-length", "passphrase-match"):
        assert f'<p class="field-feedback" id="{note}" role="status" aria-live="polite"' in form
    assert '<p class="status status-error" role="alert" data-passphrase-problem hidden></p>' in form
    assert '<button type="submit" data-busy-label="Exporting…">Export the Team</button>' in form
    assert form.count("data-secret-toggle") == 2, "both masked fields keep their reveal button"
    # The page's check is added before the shared script, so a mismatch is stopped before the form reads as busy.
    assert page.index("data-passphrase-problem]") < page.index("data-confirm-label]")


@pytest.mark.asyncio
async def test_a_mismatch_that_reaches_the_broker_is_refused_at_the_form_with_no_passphrase_shown(broker: TestClient) -> None:
    """The page's own check needs its script; the broker's check holds without it."""

    path = await _export_page(broker)

    refused = await (
        await broker.post(path, data={"action": "export", "passphrase": PASSPHRASE, "passphrase_again": PASSPHRASE + "x"})
    ).text()

    assert team_export_page.PASSPHRASES_DIFFER_MESSAGE == "Nothing was exported. The two passphrases are different; type the same one twice."
    assert (
        '><h2>Choose a passphrase</h2><p class="status status-error" role="alert">'
        f"{team_export_page.PASSPHRASES_DIFFER_MESSAGE}</p>"
    ) in _part(refused, "export-form")
    assert PASSPHRASE not in refused
    assert '<li aria-current="step">Choose a Passphrase</li>' in refused


@pytest.mark.asyncio
async def test_once_the_passphrase_is_sent_the_page_leads_with_what_happens_now(broker: TestClient, launched_team) -> None:
    path = await _export_page(broker)

    waiting = await (await broker.post(path, data={"action": "export", "passphrase": PASSPHRASE, "passphrase_again": PASSPHRASE})).text()

    assert (
        '<li data-done>Choose a Passphrase<span class="visually-hidden"> (done)</span></li>'
        '<li aria-current="step">Write the File</li><li>Move the File</li>'
    ) in waiting
    # The explanation the person already read does not stand between them and the progress.
    assert "What the File Holds" not in waiting and 'class="lede"' not in waiting
    assert (
        '<h2>Exporting the team</h2><div class="status progress-line" role="status" aria-busy="true">'
        '<span class="progress-ring" aria-hidden="true"></span><p>The launcher is writing the file.'
    ) in waiting
    assert '<p class="field-feedback" data-state="warn" role="status" aria-live="polite" data-export-wait-problem></p>' in waiting
    assert ">Close</button>" not in waiting and PASSPHRASE not in waiting

    request = take_export_request(launched_team.team_export_requests_dir)
    collected = await broker.post(
        TEAM_EXPORT_PASSPHRASE_ROUTE,
        headers=caller_headers(CALLER_OPERATOR),
        json={"export_id": request.export_id, "team_id": TEST_TEAM, "owner_person_id": "usr_owner", "process_id": 4321},
    )
    file_name = "team-20261201-093000Z.uatransfer"
    finished = await broker.post(
        TEAM_EXPORT_RESULT_ROUTE,
        headers=caller_headers(CALLER_OPERATOR),
        json={
            "export_id": request.export_id, "team_id": TEST_TEAM, "owner_person_id": "usr_owner", "ok": True,
            "collection_token": (await collected.json())["collection_token"], "file_name": file_name, "size_bytes": 48_213,
            "sections": [{"name": "people", "records": 2, "size_bytes": 812, "encrypted": False}], "error": "",
        },
    )
    assert finished.status == 200
    done = await (await broker.get(path)).text()

    assert '<li aria-current="step">Move the File</li>' in done and done.count("<li data-done>") == 2
    assert "What the File Holds" not in done
    # The file's name can be copied where the browser allows it, and the one thing to remember is said again.
    assert (
        f'<p class="copy-row"><button type="button" class="secondary-action" data-copy-text="exports/{file_name}" '
        'hidden>Copy the File Name</button><span role="status" aria-live="polite" data-copy-feedback></span></p>'
    ) in done
    assert '<p class="note">Keep the file private.' in done
    assert done.index("The team is exported") < done.index("Keep the file private.") < done.index("<h2>Next steps</h2>")
    assert 'type="password"' not in done and PASSPHRASE not in done


# -- the X sign-in and the team's X app -----------------------------------------------------------


def test_a_refused_pasted_address_stays_at_the_paste_form_apart_from_the_waiting_line() -> None:
    """The page's script rewrites the waiting line within moments; the refusal used to be in it and vanish."""

    refusal = f"That address does not belong to this sign-in. {MARKUP}"
    session = _session(
        "x", "web", roles=("member",),
        state={
            "status": "pending", "external_url": "https://x.example.test/i/oauth2/authorize?state=abc",
            "message": "Waiting for you to approve the sign-in on X.", "error": refusal,
        },
    )

    page = x_sign_in.XWebSignInFlow().render(session)

    waiting = re.search(r'<div class="status ua-markdown" id="broker-auth-status" role="status"[^>]*>', page).group(0)
    assert 'data-markdown="Waiting for you to approve the sign-in on X."' in waiting
    assert "does not belong" not in waiting
    form = _part(page, "x-paste-form")
    assert form.startswith(
        '><p class="status status-error" role="alert">That address does not belong to this sign-in. &lt;img src=x'
    )
    assert MARKUP not in page
    assert '<form method="post" action="#x-paste-form">' in form
    address = re.search(r"<textarea[^>]*>", form).group(0)
    for attribute in (
        'id="redirect_url"', 'name="redirect_url"', "required", 'spellcheck="false"', 'autocapitalize="off"',
        'aria-describedby="redirect_url-hint redirect_url-feedback"',
    ):
        assert attribute in address, attribute
    assert '<label for="redirect_url">Address X sent your browser to</label>' in form
    assert 'id="redirect_url-hint">Needed only when the page X sends you to does not load.' in form
    assert '<button type="submit" data-busy-label="Finishing…">Finish Sign-In</button>' in form
    # The check of the pasted address is added before the shared script.
    assert page.index("data-x-callback-feedback]") < page.index("data-confirm-label]")


def test_an_open_sign_in_without_a_refusal_shows_no_alert() -> None:
    session = _session("x", "web", state={"status": "pending", "external_url": "https://x.example.test/a", "message": "Waiting."})

    assert 'role="alert"' not in _part(x_sign_in.XWebSignInFlow().render(session), "x-paste-form")


def test_a_failed_save_of_the_x_app_keeps_what_was_typed_and_never_the_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    flow = x_sign_in.XTeamClientFlow()
    session = _session("x", "team_client")
    client_id = 'app-id"><script>alert(3)</script>'

    flow.submit(
        session, {"client_id": client_id, "client_secret": SECRET, "redirect_uri": "http://broker.example.test/auth/x/callback"}, LOGGER
    )
    page = flow.render(session)

    form = _part(page, "x-app-form")
    assert form.startswith('><div class="status status-error" role="alert"><div class="ua-markdown" data-markdown="The callback address must use https')
    assert "<p>Nothing was stored. Correct the value and store the app again; the client secret has to be typed again.</p></div>" in form
    assert '<form method="post" action="#x-app-form">' in form
    assert f'value="{html.escape(client_id, quote=True)}" aria-describedby="client_id-hint"' in form
    assert 'value="http://broker.example.test/auth/x/callback" aria-describedby="redirect_uri-hint"' in form
    assert SECRET not in page and "<script>alert(3)</script>" not in page
    secret = re.search(r"<input[^>]*\bid=\"client_secret\"[^>]*>", form).group(0)
    assert 'value=""' in secret and 'aria-describedby="client_secret-hint"' in secret and 'type="password"' in secret
    assert '<button type="submit" data-busy-label="Storing…">Store the team\'s app</button>' in form

    # A save that works forgets what was typed.
    monkeypatch.setattr(x_sign_in, "write_credential_state", lambda *_args, **_kwargs: ToolResult(status="success", content={}))
    flow.submit(session, {"client_id": "app-id", "client_secret": SECRET, "redirect_uri": "https://broker.example.test/auth/x/callback"}, LOGGER)
    assert session.state["status"] == "success" and x_sign_in._TYPED_APP not in session.state and "error" not in session.state
    assert "The team's X sign-in app is stored." in flow.render(session)


def test_a_new_x_app_form_is_empty_and_carries_no_alert() -> None:
    form = _part(x_sign_in.XTeamClientFlow().render(_session("x", "team_client")), "x-app-form")

    assert form.startswith('><form method="post" action="#x-app-form">')
    assert 'required value="" aria-describedby="client_id-hint"' in form
    assert 'value="" aria-describedby="redirect_uri-hint" data-callback-path="/auth/x/callback"' in form


@pytest.mark.parametrize(
    ("error", "restarts"),
    [(x_sign_in.CLIENT_MISSING_MESSAGE, 1), ("X sent an answer the broker does not understand.", 1)],
)
def test_a_sign_in_that_did_not_finish_says_once_how_to_start_again(error: str, restarts: int) -> None:
    session = _session("x", "web", state={"status": "error", "error": error})

    page = x_sign_in.XWebSignInFlow().render(session)

    assert f'<div class="status status-error" role="alert"><div class="ua-markdown" data-markdown="{html.escape(error, quote=True)}">' in page
    assert "<p>Nothing was stored from this attempt.</p>" in page
    body = _main(page)
    assert body.count(x_sign_in.SIGN_IN_COMMAND) == restarts
    assert ">Close Page</button>" in body


def test_a_person_who_may_not_set_the_x_app_is_told_who_can() -> None:
    flow = x_sign_in.XTeamClientFlow()
    session = _session("x", "team_client", roles=("member",))

    flow.submit(session, {"client_id": "app-id", "client_secret": SECRET, "redirect_uri": "https://b.example.test/cb"}, LOGGER)
    page = flow.render(session)

    assert '<div class="status status-error" role="alert">' in page
    assert f"A team administrator or owner opens this page with <code>{x_sign_in.TEAM_CLIENT_COMMAND}</code>." in page
    assert ">Close Page</button>" in page and SECRET not in page and "<form" not in _main(page)


# -- a declined page ------------------------------------------------------------------------------


def test_a_declined_page_says_how_to_answer_it_after_all() -> None:
    page = declined_page("GitHub")
    perhaps_signed_in = declined_page("GitHub", sign_in_may_remain=True)

    assert "Nothing was saved, and the page is closed. If an agent asked for it, it is told." in page
    assert "<p>To answer it after all, ask the agent again or run the command that opened this page.</p>" in page
    # A sign-in that may remain still claims nothing about saving.
    assert "Nothing was saved" not in perhaps_signed_in and "To answer it after all" not in perhaps_signed_in


# -- Status findings ------------------------------------------------------------------------------


def _person(person_id: str) -> SimpleNamespace:
    return SimpleNamespace(person_id=person_id, standing=PersonStanding.ACTIVE)


def _settings(person_id: str, *, own_model: bool) -> PersonSettingsV1:
    profile = PersonModelProfileV1(
        kind=EndpointKind.OPENAI_COMPATIBLE, base_url="https://mine.example.test/v1", model_id="mine/model", tested_at_utc=NOW
    )
    return PersonSettingsV1(
        team_id=TEST_TEAM, person_id=person_id, uses_team_keys=False, own_model=profile if own_model else None, changed_at_utc=NOW
    )


@pytest.mark.parametrize(
    ("people", "waiting_title", "own_title", "own_summary"),
    [
        (1, "1 person cannot use agents until they set up their own model", "1 person uses their own model provider", "this person"),
        (2, "2 people cannot use agents until they set up their own model", "2 people use their own model provider", "these people"),
    ],
)
def test_findings_about_people_count_them_in_words(people: int, waiting_title: str, own_title: str, own_summary: str) -> None:
    waiting = [f"usr_waiting_{index}" for index in range(people)]
    own = [f"usr_own_{index}" for index in range(people)]

    findings = status_page.person_settings_findings(
        [_person(person_id) for person_id in waiting + own],
        [_settings(person_id, own_model=False) for person_id in waiting] + [_settings(person_id, own_model=True) for person_id in own],
    )

    assert [finding.title for finding in findings] == [waiting_title, own_title]
    assert f"Agents send all work for {own_summary}, with its conversation" in findings[1].summary
    assert all("(s)" not in finding.title + finding.summary for finding in findings)
    assert findings[0].action.startswith("They set up their model with /auth model me")


@pytest.mark.parametrize(("count", "expected"), [(1, "1 notice for administrators"), (3, "3 notices for administrators")])
def test_a_notice_no_administrator_could_see_is_said_in_plain_words(tmp_path: Path, count: int, expected: str) -> None:
    from runtime_settings.instance_config import GatewayInstanceConfig

    config = GatewayInstanceConfig.create(
        instance_name="status", instance_root=str(tmp_path / "instance"), team_id="team_status", timezone="UTC"
    )

    async def model_key_status() -> dict:
        return {"endpoints": []}

    events = [SimpleNamespace(edge_id="slack", notice_id=f"notice_{index}", reason="no_admin_session", observed_at_utc=NOW) for index in range(count)]
    page = status_page.StatusPage(
        config=config, model_key_status=model_key_status, send_notice_once=lambda _notice: True, now=lambda: NOW,
        admin_notify_no_target_events=lambda: events,
    )

    (finding,) = page._admin_notify_findings()

    assert finding.finding_id == "admin_notify_no_target:slack"
    assert finding.title == "Notices for administrators could not be shown in chat on 'slack'"
    assert finding.summary.startswith(f"{expected} arrived for the chat app 'slack' while no administrator had an open chat session")
    assert finding.summary.endswith(f"so {'it was' if count == 1 else 'they were'} not shown in chat.")
    assert "(s)" not in finding.summary and "gateway edge" not in finding.title + finding.summary
    assert finding.action.startswith("Sign in as an administrator")
    assert f"count={count}" in finding.details and "edge=slack" in finding.details


# -- the workflow page's refusals -----------------------------------------------------------------


def _workflow_page(reviews: list[dict], *, person: object | None = SimpleNamespace()) -> GatewayAccessWorkflowPage:
    page = GatewayAccessWorkflowPage(service=SimpleNamespace(), access_inbox=SimpleNamespace(person=lambda _owner: person), team_id=TEST_TEAM)
    page._ready_reviews = lambda _workflow_id, _owner_id: reviews  # type: ignore[method-assign]
    return page


def test_choosing_the_same_request_twice_is_refused_with_what_to_do() -> None:
    selection = WorkflowDecisionsV2.model_validate(
        {"decisions": [{"request_id": "req_1", "choice": "approve"}, {"request_id": "req_1", "choice": "deny"}]}
    )

    with pytest.raises(WorkflowPageRefused) as refused:
        _workflow_page([])._preflight("wf_1", "usr_owner", selection)

    assert str(refused.value) == (
        "The same request was chosen twice, so nothing was decided. Refresh the page and choose each request once."
    )


def test_a_person_who_left_the_team_is_told_why_they_cannot_decide() -> None:
    from access_control.decisions import HandDownRefused

    page = GatewayAccessWorkflowPage(
        service=SimpleNamespace(require_owner=lambda *_args, **_kwargs: SimpleNamespace(), task_status=lambda _record: None),
        access_inbox=SimpleNamespace(person=lambda _owner: None),
        team_id=TEST_TEAM,
    )

    with pytest.raises(HandDownRefused) as refused:
        page._ready_reviews("wf_1", "usr_gone")

    assert str(refused.value) == (
        "You are not an active member of this team, so you cannot decide these requests. "
        "Ask a team administrator if you did not expect this."
    )
