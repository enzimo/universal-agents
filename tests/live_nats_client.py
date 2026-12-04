import asyncio
import json
import logging
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Add parent directory to path to import strands components
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageMeta
from custom_transport.nats_adapter import NatsTransportAdapter, NatsTransportConfig
from id_generation import new_id_suffix
from runtime_settings.transport import TransportSettings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_RESULTS_ROOT = PROJECT_ROOT / "test_results"
TEST_DATA_ROOT = TEST_RESULTS_ROOT / "test_data"
LIVE_TEST_SKILL_ARTIFACT_DIRS = {
    "5": [
        PROJECT_ROOT / ".skills" / "weather-checker",
    ],
}


def _load_live_nats_env() -> None:
    debug_env = Path(os.getenv("TEAM_NATS_LIVE_ENV", str(PROJECT_ROOT / "debug.env")))
    if debug_env.is_file():
        load_dotenv(debug_env, override=False)


def resolve_live_transport_settings() -> TransportSettings:
    """Resolve one transport for all participants using production precedence."""
    from assistant_gateway.runtime_config import load_runtime_config_file
    from config_loader import load_config

    _load_live_nats_env()
    explicit_path = os.getenv("TEAM_NATS_LIVE_CONFIG") or os.getenv("UA_LIVE_CONFIG")
    config_path = Path(explicit_path or PROJECT_ROOT / "config.yaml").expanduser()
    if explicit_path or config_path.is_file():
        config = load_runtime_config_file(config_path)
    else:
        config = load_config(None, search_default_paths=False)
    settings = TransportSettings.model_validate(config.get("transport", {}))
    if not settings.nats_servers:
        settings.nats_servers = [settings.nats_url]
    return settings


def nats_servers_from_env() -> list[str]:
    return resolve_live_transport_settings().nats_servers


def nats_transport_config_from_env(
    *,
    transport: TransportSettings | None = None,
    servers: list[str] | None = None,
    **overrides: object,
) -> NatsTransportConfig:
    """Build the live-test transport with the production NATS auth contract."""

    settings = transport if transport is not None else resolve_live_transport_settings()
    # transport.queues and transport.nats configure protocol 1 streams and operator-mode
    # credentials rather than a single NATS client connection.
    values = settings.model_dump(exclude={"type", "nats_url", "nats", "queues"})
    for source, target in (
        ("nats_servers", "servers"),
        ("nats_name", "name"),
    ):
        values[target] = values.pop(source)
    values["servers"] = servers or settings.nats_servers or [settings.nats_url]
    values.update(overrides)
    return NatsTransportConfig(**values)


def nats_connect_options(config: NatsTransportConfig) -> dict[str, Any]:
    """``nats.connect`` arguments for ``config``'s servers and login, as the transport adapter passes them.

    For a test helper's own plain connection to the live server. The credentials file counts
    too: a server that accepts only that file refuses a connection without it.
    """

    options: dict[str, Any] = {"servers": list(config.servers)}
    if config.credential_source is not None:
        options["user_jwt_cb"] = config.credential_source.user_jwt_cb
        options["signature_cb"] = config.credential_source.signature_cb
    elif config.credentials_file:
        options["user_credentials"] = config.credentials_file
    return options


def response_route_for_team(team_id: str) -> str:
    return f"{team_id}_gateway_live_user_{new_id_suffix()}_response"


class LiveNatsQueue:
    def __init__(self, name: str) -> None:
        self.name = name
        self._messages: asyncio.Queue[MessageEnvelope] = asyncio.Queue()

    async def push(self, envelope: MessageEnvelope) -> None:
        await self._messages.put(envelope)

    async def get(self, *, timeout: float) -> MessageEnvelope:
        return await asyncio.wait_for(self._messages.get(), timeout=timeout)

    async def purge(self) -> None:
        while not self._messages.empty():
            self._messages.get_nowait()


class LiveNatsClient:
    def __init__(
        self,
        team_id: str,
        *,
        transport: TransportSettings | None = None,
        servers: list[str] | None = None,
    ) -> None:
        self.team_id = team_id
        config = nats_transport_config_from_env(
            transport=transport,
            servers=servers,
            name=f"live-nats-client-{new_id_suffix()}",
        )
        self.adapter = NatsTransportAdapter(
            config=config,
            team_id=team_id,
            logger=logger,
        )

    async def __aenter__(self) -> "LiveNatsClient":
        await self.adapter.connect()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.adapter.close()


def _ensure_response_metadata(envelope: MessageEnvelope, default_from_agent_name: str = "user") -> MessageEnvelope:
    """
    Normalize live-test requests so response semantics are explicit.

    The live tests always expect a reply on `response_routing_key`. Mark those
    requests accordingly so the serialized payload shown to the runtime and the
    LLM is internally consistent.
    """
    if envelope.msg_meta is None:
        envelope.msg_meta = MessageMeta(from_agent_name=default_from_agent_name)

    if envelope.msg_header and envelope.msg_header.response_routing_key:
        envelope.msg_meta.is_response_requested = True

    if not envelope.msg_meta.from_agent_name:
        envelope.msg_meta.from_agent_name = default_from_agent_name

    return envelope


def extract_test_number(template_path: str) -> str:
    """Extract the leading numeric test identifier from a template filename."""
    template_name = Path(template_path).name
    match = re.match(r"(?P<test_number>\d+)", template_name)
    if not match:
        raise ValueError(f"Template filename must start with a numeric test id: {template_name}")
    return match.group("test_number")


def prepare_test_result_dir(template_path: str) -> Path:
    """Reset and recreate the per-test result directory under `test_results/`."""
    test_number = extract_test_number(template_path)
    result_dir = TEST_RESULTS_ROOT / f"test_{test_number}"
    if result_dir.exists():
        shutil.rmtree(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir


def cleanup_live_test_artifacts(template_path: str) -> list[str]:
    """
    Remove residual artifacts that would invalidate a fresh live-test run.

    This is primarily used for tests that intentionally create reusable runtime
    assets, such as filesystem-backed skills under `.skills/`.
    """
    test_number = extract_test_number(template_path)
    removed_paths: list[str] = []
    for path in LIVE_TEST_SKILL_ARTIFACT_DIRS.get(test_number, []):
        if not path.exists():
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed_paths.append(str(path))
    return removed_paths


def get_live_test_task_history_db_path() -> Path:
    """Return the shared SQLite task-history DB path used across live tests."""
    TEST_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    return TEST_DATA_ROOT / "task_history.db"


def write_json_file(path: Path, payload: dict | list) -> None:
    """Write structured JSON to disk with stable formatting."""
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def append_jsonl_file(path: Path, payload: dict) -> None:
    """Append one JSON object per line for lightweight event tracing."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str) + "\n")


def persist_final_answer(
    result_dir: Path,
    correlation_id: str,
    task_text: str,
    answer_text: str,
    response_envelope: MessageEnvelope,
) -> None:
    """Persist the final answer for this test run inside its result directory."""
    answer_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "correlation_id": correlation_id,
        "task": task_text,
        "answer": answer_text,
    }
    write_json_file(result_dir / "final_answer.json", answer_payload)
    (result_dir / "final_answer.txt").write_text(answer_text, encoding="utf-8")
    write_json_file(result_dir / "final_response_envelope.json", response_envelope.model_dump(mode="json"))
    logger.info(f"Stored final answer artifacts in {result_dir}")

async def discover_manager_id(client: LiveNatsClient, team_id: str, user_queue: LiveNatsQueue) -> str:
    """The team lead's agent id, from the agents' own status rows in the team's database.

    Agents no longer answer a status request on the operational subject (message contract
    step 7d): who is live comes from the team's signed agent records, and every agent keeps
    its own row in ``agent_states``, the lead's marked as the lead. ``client`` and
    ``user_queue`` are kept for the callers' signature.
    """

    from custom_agents.agent_state_store import AgentStateStore

    del client, user_queue
    store = AgentStateStore(db_path=get_live_test_task_history_db_path())
    deadline = asyncio.get_running_loop().time() + 20.0
    while asyncio.get_running_loop().time() < deadline:
        leads = [row for row in store.get_all()
                 if row.team_id == team_id and row.is_team_lead and not row.is_exiting]
        if leads:
            lead = max(leads, key=lambda row: str(row.last_seen_at or ""))
            logger.info("Found the team lead with ID: %s", lead.self_id)
            return str(lead.self_id)
        await asyncio.sleep(0.5)
    logger.error("No live team lead in the team's status rows (is the team running?)")
    sys.exit(1)
