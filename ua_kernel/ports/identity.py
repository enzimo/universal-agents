"""P33a AuthorityVerifierPort: narrow Protocol for authority-token verification (impl: DP11)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Final, Optional, Protocol

REFUSAL_BAD_AUTHORITY: Final[str] = "bad_authority"


class IdentityRejected(PermissionError):
    """An authority token is missing, malformed, forged, expired, revoked, or from the wrong issuer."""

    def __init__(self, message: str, *, code: str = REFUSAL_BAD_AUTHORITY) -> None:
        super().__init__(message)
        self.code = code


class AuthorityTokenVerifierProtocol(Protocol):
    """Minimal verification surface required by storage/change_ledger (impl: DP11)."""

    def verify_schedule_permit(
        self,
        raw_token: Any,
        *,
        team_id: str,
        now: Optional[datetime] = None,
        check_expiry: bool = True,
        require_active_person: bool = True,
    ) -> Any: ...

    def verify_historical_root_task(
        self,
        raw_token: Any,
        *,
        team_id: str,
        now: Optional[datetime] = None,
    ) -> Any: ...


class AuthorityVerifierPort(Protocol):
    """Process-wide authority verifier provider (P33a, impl: DP11 access_control.authority_verifier)."""

    def get_process_verifier(self) -> AuthorityTokenVerifierProtocol | None: ...

    def default_verifier(self) -> AuthorityTokenVerifierProtocol: ...
