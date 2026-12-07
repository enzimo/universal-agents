"""Who this host is when it signs: its certificate's ids and the agent sessions it holds.

A frame's issuer names the host's installation, team, runtime, membership and
revocation epochs and key id, all from its current certificate, plus the agent and
session when the host signs for one of its agents (README "Who sent it"). The
receiver looks every one of them up; nothing here is trusted by itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Optional

from custom_messages.wire.kinds import INSTALLATION_SCOPE
from custom_messages.wire.trust import AgentSession, HostCertificate
from custom_transport.protocol1.host_keys import HostKeys


class IdentityError(ValueError):
    """The host's keys and certificate do not belong together, or it signs for an agent it holds no session for."""


@dataclass(frozen=True)
class HostIdentity:
    """A host's signing identity: its keys, the certificate that names them, and its agents' sessions."""

    keys: HostKeys
    certificate: HostCertificate
    # agent id -> session id, for the agents this host runs (sessions.open).
    sessions: Mapping[str, str] = field(default_factory=dict)
    # Optional agent id -> AgentSession record (carries started_at / ends_at for C01 pending-sign checks).
    session_records: Mapping[str, AgentSession] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.certificate.runtime != self.keys.runtime or self.certificate.key_id != self.keys.key_id:
            raise IdentityError("the certificate names another host or key than this host's keys")

    @property
    def installation(self) -> str:
        return self.certificate.installation

    @property
    def runtime(self) -> str:
        return self.certificate.runtime

    def with_certificate(self, certificate: HostCertificate) -> "HostIdentity":
        """The same host after a renewal: its new certificate, its agents' sessions kept."""

        return HostIdentity(self.keys, certificate, dict(self.sessions), dict(self.session_records))

    def with_keys(self, keys: HostKeys) -> "HostIdentity":
        """The same host after promoting a rotated NATS key, keeping its certificate and sessions."""

        return HostIdentity(keys, self.certificate, dict(self.sessions), dict(self.session_records))

    def with_session(
        self,
        agent: str,
        session: str,
        *,
        record: Optional[AgentSession] = None,
    ) -> "HostIdentity":
        records = dict(self.session_records)
        if record is not None:
            records[agent] = record
        else:
            records.pop(agent, None)
        return HostIdentity(self.keys, self.certificate, {**self.sessions, agent: session}, records)

    def without_session(self, agent: str) -> "HostIdentity":
        return HostIdentity(
            self.keys,
            self.certificate,
            {key: value for key, value in self.sessions.items() if key != agent},
            {key: value for key, value in self.session_records.items() if key != agent},
        )

    def can_sign_at(
        self,
        *,
        team: str,
        agent: Optional[str],
        moment: datetime,
        trust_store: Any = None,
    ) -> bool:
        """Whether this host's certificate and (when signing for an agent) session cover ``moment`` (Lead ruling C01, C19, C20).

        - Raises ``IdentityError`` immediately for lasting misconfigurations (certificate does not
          serve ``team``) rather than silently holding them in ``pending_sign``.
        - Uses ``trust_store.agent_session(...)`` when supplied so in-place ``sessions.renew``
          updates are observed immediately from the single source of truth (C19).
        """

        if team not in self.certificate.teams and team != INSTALLATION_SCOPE:
            raise IdentityError(f"the certificate does not serve team {team!r}")
        if not self.certificate.valid_at(moment):
            return False
        if agent is not None:
            session_id = self.sessions.get(agent)
            if session_id is None:
                return False
            rec: Optional[AgentSession] = None
            if trust_store is not None and callable(getattr(trust_store, "agent_session", None)):
                rec = trust_store.agent_session(self.installation, team, session_id)
            if rec is None:
                rec = self.session_records.get(agent)
            if rec is not None and not rec.covers(moment):
                return False
        return True

    def issuer(self, team: str, agent: Optional[str] = None) -> dict[str, Any]:
        """The frame's issuer: this host for ``team``, and the agent and its session when it signs for one."""

        if team not in self.certificate.teams and team != INSTALLATION_SCOPE:
            raise IdentityError(f"the certificate does not serve team {team!r}")
        issuer: dict[str, Any] = {
            "installation": self.installation,
            "team": team,
            "runtime": self.runtime,
            "membership_epoch": self.certificate.membership_epoch,
            "revocation_epoch": self.certificate.revocation_epoch,
            "key_id": self.keys.key_id,
        }
        if agent is not None:
            session = self.sessions.get(agent)
            if session is None:
                raise IdentityError(f"this host holds no session for agent {agent!r}")
            issuer = {**issuer, "agent": agent, "session": session}
        return issuer
