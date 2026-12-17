"""Authority-verification refusal type for task and command identity.

Shared issuer constants and ``DEFAULT_CONTEXT_LIFETIME`` live in
``ua_kernel.identity_defaults``.
"""

from __future__ import annotations

from access_control.authority_verifier import IdentityRejected

__all__ = [
    "IdentityRejected",
]
