"""A photo sent in one turn stays usable in the next turn of the same conversation.

Regression for the reported defect: a person sends a photo, gets an answer,
then asks a follow-up about it, and the team lead can no longer name or open
the photo. The conversation record kept each turn's text only, and every way
to look a file up (the prompt's attachment list, ``inspect_user_attachment``,
``load_local_media_for_model_context``) saw only the current request's own
message.

The test uses real parts end to end: the gateway's own upload storage
(``assistant_gateway.inbound_attachments``), an Ed25519-signed task context
for the person, the real admission path
(``task_message_runtime.handle_task_request``), real SQLite task and
conversation stores, the lead's real ``DefaultContextEngine`` and the real
tools. Turn 2 runs in a restarted lead over the same databases, so nothing
depends on memory kept from turn 1.

The scenario itself is checked on its own
(``test_the_follow_up_scenario_is_set_up_as_a_real_second_turn``), so a
broken setup is reported as such rather than as a missing behavior. Each
check below failed on main before this change (the saved run is in the
change's review notes).

Covers, for turn 2 (the follow-up, which has no files of its own):
- its prompt lists the photo from turn 1 by name and id;
- ``inspect_user_attachment`` opens the photo by id;
- ``load_local_media_for_model_context`` loads the photo by id;
- ``get_conversation_context_slice`` shows the photo on turn 1;
- none of these show the model where the upload is stored.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from access_control.ownership import request_context_id
from assistant_gateway.inbound_attachments import (
    InboundAttachmentStoragePolicy,
    store_inbound_attachment_bytes_with_policy,
)
from custom_agents import task_message_runtime
from custom_agents.context_engine import ContextAssemblyRequest
from custom_agents.conversation_runtime import finalize_conversation_turn
from custom_agents.conversation_store import ConversationStore
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.envelope_v1 import CommsMessage
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_context,
    use_broker_authority_verifier,
)
from tests.task_work_support import use_agent
from ua_kernel.instance_layout import InstanceLayout

pytestmark = pytest.mark.integration

# The admission harness (tests.test_turn_action_outbox._make_agent) runs in this team.
TEAM = "test_team"
ANN = "usr_ann"
CONVERSATION = "conv_photo"
SESSION = "web:ann-session"
FIRST, FOLLOW_UP = "task_photo", "task_follow_up"
PHOTO_NAME = "garden plant.png"
PHOTO_BYTES = b"\x89PNG\r\n\x1a\n" + bytes(range(64))


@pytest.fixture(autouse=True)
def _verify_keys(monkeypatch: pytest.MonkeyPatch):
    forget_task_context_keys()
    use_broker_authority_verifier()
    yield
    forget_task_context_keys()


@dataclass(frozen=True)
class _FollowUp:
    """Turn 2's lead (restarted over turn 1's databases) and the photo turn 1 received."""

    lead: Any
    layout: InstanceLayout
    photo: UserTaskAttachment
    upload: Path


class _TestUploadDirBlobStore:
    """Test-only UA1_BLOBS double serving files written under ``layout.uploads_dir`` by SHA-256."""

    def __init__(self, uploads_dir: Path) -> None:
        self._uploads_dir = uploads_dir

    async def get(self, ref: Any, *, max_bytes: int | None = None) -> bytes:
        from custom_transport.protocol1.blobs import (
            BlobNotFound,
            BlobTooLarge,
            sha256_unpadded,
        )

        wanted = ref.get("sha256") if isinstance(ref, dict) else getattr(ref, "sha256", None)
        if not wanted or not self._uploads_dir.exists():
            raise BlobNotFound(f"blob not found: {wanted}")
        for path in self._uploads_dir.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            data = path.read_bytes()
            if sha256_unpadded(data) == wanted:
                if max_bytes is not None and len(data) > max_bytes:
                    raise BlobTooLarge(f"blob {wanted} exceeds {max_bytes}")
                return data
        raise BlobNotFound(f"blob not found: {wanted}")


_TEST_AGENT_BLOB_STORES: dict[int, tuple[Any, Any]] = {}


def set_test_blob_store(agent: Any, blob_store: Any) -> None:
    """Register a test blob store for ``agent`` read via ``agent_requests.agent_blob_store`` (C25).

    Leaves ``agent.protocol1.work_bridge`` untouched so Protocol 1 branches stay inactive unless
    the test explicitly wires a bridge. Cleared after every test by ``tests/conftest.py``.
    """
    _TEST_AGENT_BLOB_STORES[id(agent)] = (agent, blob_store)


def get_test_blob_store(agent: Any) -> Any:
    """Return the test blob store registered for ``agent``, if any."""
    entry = _TEST_AGENT_BLOB_STORES.get(id(agent))
    if entry is not None and entry[0] is agent:
        return entry[1]
    return None


def clear_test_blob_stores() -> None:
    """Clear per-test agent blob store registrations."""
    _TEST_AGENT_BLOB_STORES.clear()


def _lead(tmp_path: Path, layout: InstanceLayout):
    """The team lead as the admission path sees it, with its stores in the instance's task database."""

    from tests.test_turn_action_outbox import _make_agent

    db_path = str(tmp_path / "tasks.db")
    tasks = TaskManager(db_path=db_path)
    tasks.set_owner_identity("lead", "Lead", TEAM, "TeamArchitect")
    agent = _make_agent(tmp_path, task_manager=tasks, instance_root=str(layout.root))
    agent.stores.conversation_store = ConversationStore(db_path, artifacts_dir=tmp_path / "conversation_artifacts")
    set_test_blob_store(agent, _TestUploadDirBlobStore(layout.uploads_dir))
    agent.supports_image_input = True
    # The engine reads the conversation store it was built with.
    agent._create_context_engine()
    return agent


async def _admit(
    agent, *, task_id: str, text: str, attachments: list[UserTaskAttachment], conversation_id: str = CONVERSATION
) -> None:
    """Admit Ann's request ``task_id`` in ``conversation_id`` as the gateway sends it."""

    task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=text, attachments=attachments)
    # As the gateway signs a new request: naming its task and conversation, with
    # an id bound to the request and its files, vouches for those files.
    signed = signed_task_context(
        ANN,
        team_id=TEAM,
        roles=("member",),
        root_task_id=task_id,
        request_id=request_context_id(task, conversation_id=conversation_id),
    )
    await task_message_runtime.handle_task_request(
        agent,
        task,
        MessageHeader(from_agent_id="gateway", response_routing_key="test_team_gateway_response"),
        MessageMeta(
            conversation_id=conversation_id,
            msg_correlation_id=f"corr_{task_id}",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ANN, session_key=SESSION, task_context=signed),
        ),
    )


async def _answer(agent, task_id: str, answer: str) -> None:
    """Finish a turn the way the runtime does, recording the answer in the conversation."""

    info = agent.task_manager.get_task_info(task_id)
    info.task.answer = answer
    await finalize_conversation_turn(
        conversation_store=agent.stores.conversation_store,
        conversation_compactor=None,
        conversation_artifact_offloader=None,
        strands_messages=[],
        task_manager=agent.task_manager,
        task_info=info,
        task_status=ProgressState.COMPLETED.value,
        logger=logging.getLogger("test.conversation_attachments"),
        agent_id=agent.id,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent=agent,
    )


@pytest_asyncio.fixture
async def follow_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _FollowUp:
    # The test plays each turn itself, so admission does not start the queue
    # drain that would run a model turn in the background.
    monkeypatch.setattr("custom_agents.pending_work_runtime.schedule_pending_work", lambda _agent: None)
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    stored = store_inbound_attachment_bytes_with_policy(
        data=PHOTO_BYTES,
        filename=PHOTO_NAME,
        content_type="image/png",
        policy=InboundAttachmentStoragePolicy(cache_dir=layout.uploads_dir),
        session_key=SESSION,
        conversation_id=CONVERSATION,
        origin="web_chat",
    )

    first_lead = _lead(tmp_path, layout)
    await _admit(first_lead, task_id=FIRST, text="What plant is this?", attachments=[stored.attachment])
    await _answer(first_lead, FIRST, "It looks like a young fig tree.")

    lead = _lead(tmp_path, layout)
    blob_ref = stored.attachment.blob_ref()
    assert blob_ref is not None
    blob_payloads = {str(blob_ref["sha256"]): PHOTO_BYTES}

    class _BlobStore:
        async def get(self, ref: dict[str, Any], *, max_bytes: int | None = None) -> bytes:
            del max_bytes
            return blob_payloads[str(ref["sha256"])]

    set_test_blob_store(lead, _BlobStore())
    await _admit(lead, task_id=FOLLOW_UP, text="How often should I water the plant in that photo?", attachments=[])
    use_agent(lead, FOLLOW_UP)
    return _FollowUp(lead=lead, layout=layout, photo=stored.attachment, upload=stored.local_path)


def _follow_up_prompt(lead) -> Any:
    info = lead.task_manager.get_task_info(FOLLOW_UP)
    return lead.strands_runtime.context_engine.assemble(
        ContextAssemblyRequest(
            incoming_content=info.task,
            incoming_header=info.header,
            incoming_meta=info.meta,
            identity_meta=info.meta,
            execution_task_id=FOLLOW_UP,
            incoming_message_json=CommsMessage(msg_content=info.task, msg_meta=info.meta).model_dump_json(),
        )
    )


def _payload(result: dict) -> dict:
    return json.loads(result["content"][0]["text"])


def _sections(assembly: Any) -> dict[str, str]:
    return {section.name: section.text for section in assembly.sections}
