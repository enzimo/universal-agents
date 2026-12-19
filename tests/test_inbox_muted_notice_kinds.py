"""Tests for gateway.inbox_muted_notice_kinds operator setting and TeamLead self-config."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from assistant_gateway.access_inbox import (
    GatewayAccessInbox,
    NoticeQuery,
    access_inbox_settings,
)
from assistant_gateway.access_setup import MembershipRoles
from custom_agents.runtime_setting_registry import (
    RUNTIME_SETTING_REGISTRY,
    SettingDecisionClass,
    SettingPersistenceTarget,
    SettingTargetScope,
)
from custom_agents.runtime_setting_values import coerce_runtime_setting_value
from custom_messages.contracts.access_v2 import (
    AccessNoticeKind,
    AccessNoticeV1,
    MUTABLE_INBOX_NOTICE_KINDS,
    NON_MUTABLE_INBOX_NOTICE_KINDS,
    normalize_muted_inbox_notice_kinds,
)
from custom_messages.contracts.runtime_v1 import RESTART_SCOPE_NONE
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.access_repository import AccessRepository
from ua_kernel.person_roles import PERSON_ROLE_ADMIN


TEAM = "team_muted_notices"


class _FakeMemberships(MembershipRoles):
    def __init__(self, team_id: str, admin_id: str) -> None:
        self._team_id = team_id
        self._admin_id = admin_id

    def roles_of(self, person_id: str, team_id: str) -> tuple[str, ...] | None:
        if team_id == self._team_id and person_id == self._admin_id:
            return (PERSON_ROLE_ADMIN,)
        return None

    def person(self, person_id: str, team_id: str):  # type: ignore[override]
        from types import SimpleNamespace

        if team_id == self._team_id and person_id == self._admin_id:
            return SimpleNamespace(
                person_id=person_id,
                canonical_user_id=person_id,
                display_name=person_id,
                roles=(PERSON_ROLE_ADMIN,),
                active=True,
                standing="active",
            )
        return None


def test_normalize_muted_notice_kinds_validates_deduplicates_and_protects_security_kinds() -> None:
    assert normalize_muted_inbox_notice_kinds(None) == []
    assert normalize_muted_inbox_notice_kinds([]) == []
    assert normalize_muted_inbox_notice_kinds(" work_stuck , queued_message_expiring , work_stuck ") == [
        "queued_message_expiring",
        "work_stuck",
    ]
    assert "queued_message_expiring" in MUTABLE_INBOX_NOTICE_KINDS

    with pytest.raises(ValueError, match="Unknown Inbox notice kind"):
        normalize_muted_inbox_notice_kinds(["not_a_real_notice_kind"])

    for critical in NON_MUTABLE_INBOX_NOTICE_KINDS:
        with pytest.raises(ValueError, match="security-critical and cannot be muted"):
            normalize_muted_inbox_notice_kinds([critical.value])


def test_runtime_setting_registry_exposes_gateway_inbox_muted_notice_kinds_for_team_lead() -> None:
    definition = RUNTIME_SETTING_REGISTRY["gateway.inbox_muted_notice_kinds"]
    assert definition.value_type == "list_str"
    assert definition.persistence_target is SettingPersistenceTarget.INSTANCE_CONFIG
    assert definition.default_target_scope is SettingTargetScope.TEAM
    assert definition.decision_class is SettingDecisionClass.LEAD_MANAGED
    assert definition.restart_scope == RESTART_SCOPE_NONE
    assert "queued_message_expiring" in definition.choices

    assert coerce_runtime_setting_value("queued_message_expiring, storage_usage", definition) == [
        "queued_message_expiring",
        "storage_usage",
    ]
    with pytest.raises(ValueError, match="security-critical"):
        coerce_runtime_setting_value(["hand_down"], definition)


def test_instance_config_round_trips_and_validates_inbox_muted_notice_kinds(tmp_path: Path) -> None:
    root = tmp_path / "instance"
    config = GatewayInstanceConfig.create(
        instance_name="muted-test",
        instance_root=str(root),
        team_id=TEAM,
        timezone="UTC",
    )
    assert config.gateway.inbox_muted_notice_kinds == []

    config.gateway.inbox_muted_notice_kinds = ["queued_message_expiring", "storage_usage"]
    config_path = root / "instance_config.yaml"
    config.save(config_path)

    reloaded = GatewayInstanceConfig.load_for_process(config_path)
    assert reloaded.gateway.inbox_muted_notice_kinds == [
        "queued_message_expiring",
        "storage_usage",
    ]


def test_access_inbox_hides_muted_kinds_and_reloads_live_without_restart(tmp_path: Path) -> None:
    root = tmp_path / "instance"
    config = GatewayInstanceConfig.create(
        instance_name="inbox-live-mute",
        instance_root=str(root),
        team_id=TEAM,
        timezone="UTC",
    )
    config_path = root / "instance_config.yaml"
    config.save(config_path)
    loaded = GatewayInstanceConfig.load_for_process(config_path)

    repo = AccessRepository(loaded.manager_storage_settings)
    now = datetime(2026, 12, 18, 5, 0, tzinfo=timezone.utc)
    repo.create_notice_if_absent(
        AccessNoticeV1(
            notice_id="expiring-1",
            team_id=TEAM,
            kind=AccessNoticeKind.QUEUED_MESSAGE_EXPIRING,
            recipient_roles=(PERSON_ROLE_ADMIN,),
            title="Queued message nearing expiry",
            summary="Old Dec 11 message.",
            created_at_utc=now,
        )
    )
    repo.create_notice_if_absent(
        AccessNoticeV1(
            notice_id="hand-down-1",
            team_id=TEAM,
            kind=AccessNoticeKind.HAND_DOWN,
            recipient_roles=(PERSON_ROLE_ADMIN,),
            title="Access handed down",
            summary="Important security notice.",
            created_at_utc=now,
        )
    )

    async def _noop_emit(_event):
        return None

    inbox = GatewayAccessInbox(
        settings=access_inbox_settings(loaded),
        memberships=_FakeMemberships(TEAM, "Alexei"),
        session_repository=None,
        proactive_session=lambda: None,
        emit_delivery_event=_noop_emit,
    )

    # Initially both notices are visible and counted.
    before = inbox._inbox("Alexei", NoticeQuery())
    assert [n["kind"] for n in before["notices"]] == ["queued_message_expiring", "hand_down"] or sorted(
        n["kind"] for n in before["notices"]
    ) == ["hand_down", "queued_message_expiring"]
    assert before["unread_notices"] == 2
    assert inbox._counts("Alexei")["unread_notices"] == 2

    # Update instance_config.yaml on disk (as TeamLead's runtime settings service does);
    # GatewayAccessInbox picks it up immediately without restart.
    loaded.gateway.inbox_muted_notice_kinds = ["queued_message_expiring"]
    loaded.save(config_path)

    after_mute = inbox._inbox("Alexei", NoticeQuery())
    assert [n["kind"] for n in after_mute["notices"]] == ["hand_down"]
    assert after_mute["unread_notices"] == 1
    assert after_mute["notices_all_total"] == 1
    assert inbox._counts("Alexei")["unread_notices"] == 1

    # Unmuting restores the stored notice immediately (nothing was deleted from the DB).
    loaded.gateway.inbox_muted_notice_kinds = []
    loaded.save(config_path)

    after_unmute = inbox._inbox("Alexei", NoticeQuery())
    assert sorted(n["kind"] for n in after_unmute["notices"]) == [
        "hand_down",
        "queued_message_expiring",
    ]
    assert after_unmute["unread_notices"] == 2
