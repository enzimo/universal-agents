"""Regression tests for defects found by an audit of the gateway's backend modules.

Each test fails on the code before its fix:

- attachments: a link planted where a shared file or folder is (the sharer's
  agents can write that folder) must not make the gateway treat what the link
  points at as shared with the recipient (``assistant_gateway.attachments``);
- file sharing: approving a sent file that is gone, or whose destination
  cannot be written safely, is a plain refusal the Inbox shows, never a server
  error; a move never removes a file that replaced the one that was sent
  (``assistant_gateway.file_sharing``);
- person departure: an upload file that cannot be examined never stops the
  removal from revoking the person's grants and account links
  (``assistant_gateway.person_departure``);
- history clean-up: upload files are deleted, and the order closes, also where
  the uploads folder is reached through a link to another disk
  (``assistant_gateway.history_cleanup``).
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService, HandDownRefused
from access_control.entities import PersonPrincipal, agent_role_resolver
from access_control.requests import AccessRequests
from assistant_gateway.attachments import (
    OUTSIDE_SOURCES,
    read_outgoing_attachment_bytes,
    stage_user_notification_attachments,
    validate_user_notification_attachments,
)
from assistant_gateway.file_sharing import FILE_DELIVERY_KIND, GatewayFileSharing
from assistant_gateway.history_cleanup import GatewayHistoryCleanup
from assistant_gateway.inbound_attachments import (
    InboundAttachmentStoragePolicy,
    store_inbound_attachment_bytes_with_policy,
)
from assistant_gateway.person_departure import GatewayPersonDeparture
from custom_messages.contracts.access_v2 import (
    AccessNoticeV1,
    AccessRequestStatus,
    AccessRequestV1,
    AccessReviewChoice,
    ChangeApprovalMode,
    GrantStatus,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.delivery_v1 import UserNotificationAttachment
from storage.access_repository import AccessRepository
from storage.config import StorageSettings, resolve_storage_settings
from storage.history_cleanup_repository import (
    ConversationSelectionV1,
    HistoryCleanupPlanV1,
    HistoryCleanupRepository,
    OrderStatus,
)
from tests.cedar_test_support import CEDAR_BINARY, needs_cedar
from ua_kernel import safe_open
from ua_kernel.gateway_domain.history import GatewayHistoryDeleted, GatewayHistoryScope
from ua_kernel.gateway_domain.identity import GatewayPersonRecordsDeleted
from ua_kernel.instance_layout import InstanceLayout, person_folder_name

TEAM = "team-audit"
LEAD = "TeamArchitect"


def _storage(path: Path) -> StorageSettings:
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(path)}})


def _layout(tmp_path: Path) -> InstanceLayout:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    return layout


# -- attachments: what another person shared -------------------------------------------------


def _attachment_config(tmp_path: Path) -> SimpleNamespace:
    layout = _layout(tmp_path)
    return SimpleNamespace(
        workspace_path=layout.workspaces_dir,
        instance_root_path=layout.root,
        manager_storage_settings=_storage(tmp_path / "manager.db"),
        manager=SimpleNamespace(team_id=TEAM),
        layout=layout,
    )


def _share(cfg: SimpleNamespace, owner: str, recipient: str, item: str, kind: TargetKind) -> None:
    AccessRepository(cfg.manager_storage_settings).create(
        GrantV1(
            grant_id=f"grant-{recipient}-{item.replace('/', '-')}",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=recipient),
            target=TargetRefV1(kind=kind, id=f"users/{person_folder_name(owner)}/{item}"),
            level="read",
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=owner),
            created_at_utc=datetime.now(timezone.utc),
        )
    )


def _home(cfg: SimpleNamespace, person_id: str) -> Path:
    home = cfg.layout.person_dir(person_id)
    home.mkdir(parents=True, exist_ok=True)
    return home


def test_a_link_where_a_shared_file_is_does_not_share_what_it_points_at(tmp_path: Path) -> None:
    cfg = _attachment_config(tmp_path)
    alice, carol = _home(cfg, "alice"), _home(cfg, "carol")
    (carol / "diary.md").write_text("carol's private diary", encoding="utf-8")
    # Alice shared plan.md with Bob; code working in her folder then put a link in its place.
    os.symlink(carol / "diary.md", alice / "plan.md")
    _share(cfg, "alice", "bob", "plan.md", TargetKind.FILE)

    for named in (alice / "plan.md", carol / "diary.md"):
        valid, errors = validate_user_notification_attachments([str(named)], config=cfg, person_id="bob")
        assert valid == [], f"{named} must not reach Bob through a link"
        assert len(errors) == 1 and OUTSIDE_SOURCES in errors[0]
    with pytest.raises(ValueError, match="outside"):
        read_outgoing_attachment_bytes(
            UserNotificationAttachment(path=str(alice / "plan.md")), config=cfg, person_id="bob"
        )


def test_a_link_where_a_shared_folder_is_does_not_share_the_folder_it_points_at(tmp_path: Path) -> None:
    cfg = _attachment_config(tmp_path)
    alice, carol = _home(cfg, "alice"), _home(cfg, "carol")
    # Outside every folder agents may use: the gateway's own state folder.
    secret = cfg.layout.state_dir / "gateway-records.txt"
    secret.parent.mkdir(parents=True, exist_ok=True)
    secret.write_text("everyone's chats", encoding="utf-8")
    os.symlink(cfg.layout.state_dir, alice / "reports")
    _share(cfg, "alice", "bob", "reports", TargetKind.FOLDER)

    for named in (alice / "reports" / secret.name, secret):
        valid, errors = validate_user_notification_attachments([str(named)], config=cfg, person_id="bob")
        assert valid == [], f"{named} must not reach Bob through a link"
        assert len(errors) == 1 and OUTSIDE_SOURCES in errors[0]

    # What really is shared stays usable: the copy made for delivery is the shared file.
    (alice / "notes").mkdir()
    (alice / "notes" / "q1.md").write_text("quarter", encoding="utf-8")
    (carol / "private").mkdir()
    (carol / "private" / "q1.md").write_text("carol's private notes", encoding="utf-8")
    _share(cfg, "alice", "bob", "notes", TargetKind.FOLDER)
    valid, errors = validate_user_notification_attachments(
        [str(alice / "notes" / "q1.md")], config=cfg, person_id="bob"
    )
    assert errors == [] and len(valid) == 1
    [staged], copy_errors = stage_user_notification_attachments(valid, config=cfg, person_id="bob")
    assert copy_errors == [] and Path(staged.path).read_text(encoding="utf-8") == "quarter"

    # A link swapped in after the check is not followed when the copy is made.
    (alice / "notes" / "q1.md").unlink()
    (alice / "notes").rmdir()
    os.symlink(carol / "private", alice / "notes")
    staged_after, copy_errors = stage_user_notification_attachments(valid, config=cfg, person_id="bob")
    assert staged_after == [] and len(copy_errors) == 1
    sent = cfg.layout.person_dir("bob") / "scratch" / "sent"
    copies = [path.read_text(encoding="utf-8") for path in sent.rglob("*") if path.is_file()]
    assert copies == ["quarter"], "nothing of Carol's was copied for Bob"


# -- file sharing: sending a file to another person ------------------------------------------


OWNER = PersonPrincipal("owner-1", TEAM, ("owner",))
ALICE = PersonPrincipal("alice", TEAM, ("member",))
BOB = PersonPrincipal("bob", TEAM, ("member",))
PEOPLE = {person.person_id: person for person in (OWNER, ALICE, BOB)}


class _Inbox:
    def __init__(self) -> None:
        self.notices: list[AccessNoticeV1] = []

    def open_review(self, request: AccessRequestV1) -> None:
        return None

    def send_notice(self, notice: AccessNoticeV1) -> None:
        self.notices.append(notice)

    def request_finished(self, request: AccessRequestV1) -> None:
        return None


class _SharingWorld:
    def __init__(self, tmp_path: Path) -> None:
        self.layout = _layout(tmp_path)
        self.service = AccessService(
            store=AccessRepository(_storage(tmp_path / "manager.db")),
            catalog=load_catalog(None),
            cedar=CedarAccessClient(binary=str(CEDAR_BINARY)),
            team_id=TEAM,
            agent_role_of=agent_role_resolver(LEAD),
        )
        self.inbox = _Inbox()
        self.sharing = GatewayFileSharing(
            requests=self.requests,
            person=PEOPLE.get,
            workspaces_dir=self.layout.workspaces_dir,
            team_people=lambda: [(person_id, person_id.title()) for person_id in PEOPLE],
            display_name=str.title,
            authorization_enabled=True,
        )

    def requests(self) -> AccessRequests:
        return AccessRequests(
            service=self.service,
            inbox=self.inbox,
            lead_agent_type=LEAD,
            appliers={FILE_DELIVERY_KIND: self.sharing},
        )

    def home(self, person: PersonPrincipal) -> Path:
        path = self.layout.person_dir(person.person_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def waiting(self) -> AccessRequestV1:
        [request] = self.service.store.list_requests(TEAM, status=AccessRequestStatus.WAITING)
        return request


@pytest.fixture
def sharing_world(tmp_path: Path):
    world = _SharingWorld(tmp_path)
    yield world
    world.service.cedar.close()


@needs_cedar
def test_approving_a_sent_file_that_is_gone_is_a_plain_refusal(sharing_world: _SharingWorld) -> None:
    world = sharing_world
    source = world.home(ALICE) / "plan.md"
    source.write_text("the plan", encoding="utf-8")
    world.sharing.send("alice", "plan.md", "bob")
    request = world.waiting()
    source.unlink()  # Alice deleted it before Bob decided

    # The web Inbox shows only HandDownRefused; anything else is a server error.
    with pytest.raises(HandDownRefused, match="send it again"):
        world.requests().decide(request.request_id, BOB, AccessReviewChoice.APPROVE)

    assert world.service.store.get_request(request.request_id).status is AccessRequestStatus.WAITING
    assert not (world.home(BOB) / "received").exists()
    # The request still waits, so Bob can close it.
    denied = world.requests().decide(request.request_id, BOB, AccessReviewChoice.DENY)
    assert denied.status is AccessRequestStatus.DENIED


@needs_cedar
def test_approving_a_delivery_into_a_linked_folder_is_a_plain_refusal(
    sharing_world: _SharingWorld, tmp_path: Path
) -> None:
    world = sharing_world
    (world.home(ALICE) / "plan.md").write_text("the plan", encoding="utf-8")
    world.sharing.send("alice", "plan.md", "bob")
    request = world.waiting()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    # Code working in Bob's folder planted a link where deliveries arrive.
    os.symlink(elsewhere, world.home(BOB) / "received")

    with pytest.raises(HandDownRefused, match="could not be written safely"):
        world.requests().decide(request.request_id, BOB, AccessReviewChoice.APPROVE)

    assert list(elsewhere.iterdir()) == [], "nothing was written through the link"
    assert world.service.store.get_request(request.request_id).status is AccessRequestStatus.WAITING


@needs_cedar
def test_a_move_keeps_a_file_that_replaced_the_one_that_was_sent(
    sharing_world: _SharingWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = sharing_world
    source = world.home(ALICE) / "draft.md"
    source.write_text("first", encoding="utf-8")
    remove_file = safe_open.remove_file

    def replaced_just_before_removal(root: Path, parts: tuple[str, ...], **options: Any) -> bool:
        # Alice's own work saves a new version between the content check and the removal.
        newer = source.with_name("draft.md.saving")
        newer.write_text("second, never sent", encoding="utf-8")
        os.replace(newer, source)
        return remove_file(root, parts, **options)

    monkeypatch.setattr(safe_open, "remove_file", replaced_just_before_removal)

    world.sharing.send("alice", "draft.md", "team/handoff", move=True)

    assert (world.layout.team_dir / "handoff" / "draft.md").read_text(encoding="utf-8") == "first"
    assert source.read_text(encoding="utf-8") == "second, never sent", "the newer file was not what was sent"


# -- person departure: deleting a removed person's records -----------------------------------


class _Clock:
    def now_utc(self) -> datetime:
        return datetime.now(timezone.utc)


class _StateStore:
    """The gateway store's part of ``forget``: it reports the removed person's upload files."""

    def __init__(self, upload_paths: tuple[str, ...]) -> None:
        self._upload_paths = upload_paths

    def list_person_session_keys(self, person_id: str) -> tuple[str, ...]:
        return ()

    def record_pending_departure_refs(
        self, team_id: str, person_id: str, refs: tuple[str, ...], *, actor_person_id: str
    ) -> tuple[str, ...]:
        return tuple(refs)

    def forget_person_records(self, person_id: str) -> GatewayPersonRecordsDeleted:
        return GatewayPersonRecordsDeleted(
            sessions=1, transcript_messages=2, sign_ins=1, attachment_paths=self._upload_paths
        )


def _departure(tmp_path: Path, upload_paths: tuple[str, ...]) -> tuple[GatewayPersonDeparture, AccessRepository]:
    layout = _layout(tmp_path)
    access = AccessRepository(_storage(tmp_path / "manager.db"))
    departure = GatewayPersonDeparture(
        state_store=_StateStore(upload_paths),  # type: ignore[arg-type]
        access=lambda: access,
        requests=lambda: None,  # type: ignore[arg-type,return-value]
        departures=lambda: None,  # type: ignore[arg-type,return-value]
        layout=layout,
        team_id=TEAM,
        clock=_Clock(),
    )
    return departure, access


def _grant_to(access: AccessRepository, person_id: str) -> GrantV1:
    return access.create(
        GrantV1(
            grant_id=f"grant-to-{person_id}",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=person_id),
            target=TargetRefV1(kind=TargetKind.FOLDER, id=f"users/{person_folder_name('alice')}/reports"),
            level="read",
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id="alice"),
            created_at_utc=datetime.now(timezone.utc),
        )
    )


def test_an_upload_that_cannot_be_examined_does_not_stop_the_removal_from_revoking_grants(tmp_path: Path) -> None:
    uploads = _layout(tmp_path).uploads_dir
    uploads.mkdir(parents=True, exist_ok=True)
    kept_elsewhere = tmp_path / "not-an-upload.txt"
    kept_elsewhere.write_text("not the gateway's to delete", encoding="utf-8")
    (uploads / "web_bob").mkdir()
    upload = uploads / "web_bob" / "att_1.png"
    upload.write_bytes(b"image")
    # The file system refuses to examine this recorded path (its name is too long), as it
    # refuses one on a disk that stopped answering; that is not "already gone".
    unexaminable = uploads / "web_bob" / ("x" * 300)
    # A folder of uploads that was replaced by a file: nothing can be left below it.
    (uploads / "telegram_bob").write_text("not a folder", encoding="utf-8")
    gone = uploads / "telegram_bob" / "att_2.png"
    departure, access = _departure(
        tmp_path, (str(unexaminable), str(gone), str(upload), str(kept_elsewhere))
    )
    grant = _grant_to(access, "bob")

    forgotten = departure.forget("bob", actor_id="owner-1")

    assert access.get(grant.grant_id).status is GrantStatus.REVOKED, "the removed person's grants are revoked"
    assert forgotten.grants_revoked == 1
    assert not upload.exists(), "the other uploads are still deleted"
    assert kept_elsewhere.exists(), "a file outside the uploads folder is never deleted"
    assert forgotten.problems == ("1 of their chat uploads could not be deleted.",)


# -- history clean-up: the gateway's part of an order ------------------------------------------


class _HistoryStore:
    """The gateway store's part of an order: it reports the upload files of the deleted records."""

    def __init__(self, upload_paths: tuple[str, ...]) -> None:
        self._upload_paths = upload_paths

    def delete_history_records(self, scope: GatewayHistoryScope, *, removable_thread: Any) -> GatewayHistoryDeleted:
        return GatewayHistoryDeleted(attachments=len(self._upload_paths), attachment_paths=self._upload_paths)

    def history_cleanup_order_ids(self) -> tuple[str, ...]:
        return ()


def _waiting_order(storage: StorageSettings) -> tuple[HistoryCleanupRepository, str]:
    now = datetime.now(timezone.utc)
    orders = HistoryCleanupRepository(storage)
    plan = HistoryCleanupPlanV1(
        order_id="history_cleanup_0123456789ab",
        team_id=TEAM,
        person_id="alice",
        actor_agent_id="agent_lead",
        actor_agent_type=LEAD,
        source_task_id="task_1",
        authority_mode="person_approval",
        what="both",
        older_than=date.fromisoformat((now - timedelta(days=100)).isoformat()[:10]),
        created_at=now.isoformat(),
        expires_at=(now + timedelta(hours=24)).isoformat(),
        selected_at=now.isoformat(),
        conversations=(
            ConversationSelectionV1(
                conversation_id="conv_whole",
                through_turn_index=2,
                whole=True,
                turns=2,
                first_at=(now - timedelta(days=400)).isoformat(),
                last_at=(now - timedelta(days=399)).isoformat(),
                latest_task_id="whole_t2",
            ),
        ),
    )
    orders.save_plan(plan, at=now)
    approval = {"mode": ChangeApprovalMode.PERSON_APPROVAL.value, "grant_id": None}
    assert orders.start_deleting(plan.order_id, approval=approval, artifact_paths=[], at=now)
    assert orders.finish_manager_part(plan.order_id, result={"conversations": 1}, at=now)
    return orders, plan.order_id


def test_a_clean_up_deletes_uploads_and_closes_where_the_uploads_folder_is_a_link(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    # The operator keeps uploads on another disk: state/uploads is a link to it.
    other_disk = tmp_path / "other-disk" / "uploads"
    other_disk.mkdir(parents=True)
    if layout.uploads_dir.exists():
        layout.uploads_dir.rmdir()
    layout.uploads_dir.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(other_disk, layout.uploads_dir)
    stored = store_inbound_attachment_bytes_with_policy(
        data=b"photo",
        filename="photo.png",
        content_type="image/png",
        policy=InboundAttachmentStoragePolicy(cache_dir=layout.uploads_dir),
        session_key="web:alice",
        conversation_id="conv_whole",
    )
    assert stored.local_path.exists()
    storage = _storage(tmp_path / "manager.db")
    orders, order_id = _waiting_order(storage)
    notices: list[AccessNoticeV1] = []

    def send_notice_once(notice: AccessNoticeV1) -> bool:
        notices.append(notice)
        return True

    cleanup = GatewayHistoryCleanup(
        team_id=TEAM,
        storage=storage,
        state_store=_HistoryStore((str(stored.local_path),)),
        uploads_dir=layout.uploads_dir,
        proactive_session_key="web:proactive",
        send_notice_once=send_notice_once,
    )

    assert cleanup.run_once_sync() == 1, "the order is applied, not retried forever"

    assert not stored.local_path.exists(), "the upload the deleted records named is gone"
    finished = orders.get(order_id)
    assert finished is not None and finished.status is OrderStatus.DONE
    assert [notice.recipient_person_id for notice in notices] == ["alice"]
