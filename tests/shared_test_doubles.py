"""Shared in-memory test doubles consolidated across multiple test suites."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

from strands.sandbox.not_a_sandbox_local_environment import NotASandboxLocalEnvironment

from access_control.account_sharing import TeamAccountSharing
from ua_kernel.gateway_domain.protocol1_ports import (
    AccessDecisionPersonRefMissing,
    GatewayAccessResolvedDispatch,
)


class RecordingBridge:
    """In-memory gateway bridge double recording inbound messages and returning scripted outbound messages."""

    def __init__(self, outbound_messages: Any = None) -> None:
        self.outbound_messages = list(outbound_messages or [])
        self.inbound_messages: list[Any] = []

    async def handle_inbound(self, inbound: Any) -> list[Any]:
        self.inbound_messages.append(inbound)
        return list(self.outbound_messages)


class InMemorySecretsStore:
    """Deterministic secret-hasher/token-generator double for people/role/departure tests."""

    def hash_secret(self, raw_secret: str) -> str:
        return f"hashed:{raw_secret}"

    def new_web_user_token(self) -> str:
        return "uauser_x"

    def new_web_user_invite(self) -> str:
        return "uainvite_x"

    def new_link_code(self) -> str:
        return "LINKCODE1"


@dataclass
class RecordingProtocol1Work:
    """In-memory gateway Protocol 1 access-decision dispatch recorder."""

    dispatches: list[GatewayAccessResolvedDispatch] = field(default_factory=list)

    async def send_access_resolved(self, dispatch: GatewayAccessResolvedDispatch) -> Any:
        if dispatch.person_ref is None and dispatch.person_ref_resolver is not None:
            resolved = await asyncio.to_thread(dispatch.person_ref_resolver)
            if not resolved:
                raise AccessDecisionPersonRefMissing("deciding person has no recorded person_ref")
            dispatch = replace(dispatch, person_ref=resolved)
        self.dispatches.append(dispatch)
        return SimpleNamespace(published=True, status="published", reason=None)


class LocalSkillAgent:
    """Minimal local-sandbox agent double for managed-skill catalog tests."""

    def __init__(self) -> None:
        self.sandbox = NotASandboxLocalEnvironment()
        values: dict[str, object] = {}
        self.state = SimpleNamespace(
            get=values.get,
            set=lambda key, value: values.__setitem__(key, value),
        )


def nats_subject_matches(pattern: str, subject: str) -> bool:
    """Match a NATS wildcard subject ``pattern`` (``*`` and trailing ``>``) against ``subject``."""

    pat_tokens = pattern.split(".")
    sub_tokens = subject.split(".")
    for idx, pat in enumerate(pat_tokens):
        if pat == ">":
            return idx < len(sub_tokens)
        if idx >= len(sub_tokens):
            return False
        if pat != "*" and pat != sub_tokens[idx]:
            return False
    return len(pat_tokens) == len(sub_tokens)


class MutableClock:
    """Controllable UTC test clock callable as ``clock()`` with ``.advance(...)``."""

    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float = 0.0, **kwargs: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds, **kwargs)
        return self.now


class RegisteredUserGateway:
    """Minimal channel-scoped user-resolution double for interactive app tests."""

    def __init__(self, channel_name: str, registered_user_ids: set[str]) -> None:
        self._channel_name = channel_name
        self.registered_user_ids = registered_user_ids

    def resolve_canonical_user(
        self, *, channel_name: str, external_user_id: str, chat_scope: str
    ) -> str | None:
        if (
            channel_name == self._channel_name
            and chat_scope == ""
            and external_user_id in self.registered_user_ids
        ):
            return "user_registered"
        return None


def no_sharing_choices(team_id: str) -> TeamAccountSharing:
    """A team that has made no sharing choices: every service uses its default sharing."""

    class _NoChoices:
        def account_sharing(self, _team_id: str, _subject: Any) -> None:
            return None

        def team_account_sharing(self, _team_id: str) -> list[Any]:
            return []

        def set_account_sharing(self, _record: Any) -> None:
            raise AssertionError("compiling a proposal records no choice")

    return TeamAccountSharing(_NoChoices(), team_id)


__all__ = [
    "InMemorySecretsStore",
    "LocalSkillAgent",
    "MutableClock",
    "RecordingBridge",
    "RecordingProtocol1Work",
    "RegisteredUserGateway",
    "nats_subject_matches",
    "no_sharing_choices",
]
