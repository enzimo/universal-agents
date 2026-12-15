"""Telemetry capture, redaction parity, Strands OTLP key classification, and OTLP ingest tests."""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path

from knowledge_base.sensitive_content import SensitiveContentRules

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


def test_shared_redaction_fixture_matches_sensitive_content_rules() -> None:
    """C16/C25: Python SensitiveContentRules and Rust redact_sensitive_text stay in sync."""

    fixture = json.loads(
        (FIXTURES_DIR / "telemetry_redaction_cases.json").read_text(encoding="utf-8")
    )
    rules = SensitiveContentRules()

    for case in fixture["must_redact"]:
        scan = rules.scan(case["text"])
        assert scan.blocked, f"SensitiveContentRules did not block case {case['label']!r}"

    for case in fixture["must_keep"]:
        scan = rules.scan(case["text"])
        assert not scan.blocked, (
            f"SensitiveContentRules unexpectedly blocked case {case['label']!r}: {scan.blocked}"
        )


def test_strands_tracer_keys_are_classified_in_shared_otlp_fixture() -> None:
    """C15/C25: Every attribute emitted by Strands' tracer is explicitly kept or dropped."""

    import strands.telemetry.tracer as strands_tracer

    fixture = json.loads(
        (FIXTURES_DIR / "telemetry_otlp_strands_keys.json").read_text(encoding="utf-8")
    )
    kept = set(fixture["kept"])
    dropped = set(fixture["dropped"])
    assert kept.isdisjoint(dropped), f"Overlapping kept/dropped OTLP keys: {kept & dropped}"

    src = inspect.getsource(strands_tracer)
    discovered = set(
        re.findall(r'"((?:gen_ai|event_loop|agent|tool|strands)\.[a-zA-Z0-9_.-]+)"', src)
    )
    assert discovered, "Expected Strands tracer source to emit OTel attributes"

    unclassified = sorted(discovered - (kept | dropped))
    assert not unclassified, (
        "Strands tracer emits OTel attribute(s) missing from "
        f"tests/fixtures/telemetry_otlp_strands_keys.json: {unclassified}"
    )
