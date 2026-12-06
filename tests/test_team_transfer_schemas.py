"""The team transfer file keeps tracked, valid JSON Schemas.

``scripts/export_team_transfer_schemas.py`` renders them. These tests fail when
a transfer model changes without re-exporting, so every change to the format
between versions is deliberate (``team_transfer`` module docstring).
"""

from __future__ import annotations

import json


from scripts.export_team_transfer_schemas import (
    DEFAULT_OUTPUT_DIR,
    stale_files,
    section_contract_digests,
)


def test_tracked_team_transfer_schemas_match_the_models() -> None:
    assert stale_files(DEFAULT_OUTPUT_DIR) == []


def test_payload_contract_changes_require_a_new_section_version() -> None:
    # The schema exporter deliberately does not regenerate this ledger.
    # Keep earlier fingerprints: bump the section version and add its converter
    # rather than replacing an existing version's contract.
    frozen = json.loads(
        (DEFAULT_OUTPUT_DIR.parent / "section-contracts.json").read_text()
    )
    for version, digest in section_contract_digests().items():
        assert frozen.get(version) == digest, (
            f"{version} changed: bump the section version, add a converter, and append the new fingerprint"
        )


def test_the_ledger_holds_one_fingerprint_per_section_version() -> None:
    # json.loads keeps the last of two equal keys without a word, so a merge that
    # leaves both branches' fingerprints for one number would pass the test above.
    def refuse_repeats(pairs: list[tuple[str, str]]) -> dict[str, str]:
        keys = [key for key, _ in pairs]
        assert len(keys) == len(set(keys)), f"repeated versions: {sorted({k for k in keys if keys.count(k) > 1})}"
        return dict(pairs)

    json.loads((DEFAULT_OUTPUT_DIR.parent / "section-contracts.json").read_text(), object_pairs_hook=refuse_repeats)
