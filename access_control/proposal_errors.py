"""Shared exception for refused access proposals (acyclic leaf for proposal submodules)."""

from __future__ import annotations


class ProposalRefused(ValueError):
    """The proposal cannot be reviewed or applied as it is; the message says why."""


class ProposalFolderTargetRefused(ProposalRefused):
    """A proposed folder target failed a confirmed on-disk rule (file-path grant or exact-spelling mismatch)."""


__all__ = ["ProposalFolderTargetRefused", "ProposalRefused"]
