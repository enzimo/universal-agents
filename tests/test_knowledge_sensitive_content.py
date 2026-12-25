"""Fixed rules for what the knowledge base never stores, and what it flags for review."""

from __future__ import annotations

import pytest

from ua_kernel.knowledge.sensitive_content import SensitiveContentRules

RULES = SensitiveContentRules()

BLOCKED = {
    "password assignment": "password: hunter2",
    "password in prose": "the password is P@ssw0rd!",
    "PIN in prose": "My PIN is 4821",
    "quoted api key": "api_key = 'sk-abcdefghijklmnopqrstuv'",
    "client secret yaml": 'client_secret: "b1946ac92492d2347c6235b4d2611184"',
    "GitHub token": "use ghp_abcdefghijklmnopqrstuvwxyz0123 for the bot",
    "AWS access key": "AKIAABCDEFGHIJKLMNOP",
    "bearer header": "Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456",
    "JWT": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
    "private key": "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA",
    "connection string": "postgresql://team:s3cret@db.internal:5432/app",
    "SSN with dashes": "SSN 123-45-6789",
    "SSN labelled digits": "social security number 123456789",
    "Visa": "card 4111 1111 1111 1111",
    "Mastercard with dashes": "5500-0000-0000-0004",
    "Amex": "378282246310005",
    "IBAN": "IBAN GB82 WEST 1234 5698 7654 32",
}

ALLOWED = {
    "prose about passwords": "password: rotate monthly",
    "instructions": "Set the password with /auth model, never in a page.",
    "placeholder": "token = <your token>",
    "environment reference": "password=${DB_PASSWORD}",
    "template": "api_key: {{ secrets.api_key }}",
    "token stored elsewhere": "the token is stored in the broker",
    "commit hash": "fixed in commit 4f2a9c1e8b7d6a5f4e3d2c1b0a9f8e7d6c5b4a3f",
    "uuid": "id 550e8400-e29b-41d4-a716-446655440000",
    "version and date": "version 1.2.3 released 2026-10-08",
    "ports and timeouts": "use port 5432 and a 30000 ms timeout",
    "placeholder connection string": "postgresql://user:<password>@host/db",
    "non-card long number": "order 1234567890123456 shipped",
    "ip address": "call 192.168.1.10",
    "pin a dependency": "pin the dependency to 2.0",
    "isbn": "ISBN 978-3-16-148410-0",
    "invalid ssn area": "case 000-12-3456",
}

REVIEW = {
    "email": ("mail alice@example.com", "email_address"),
    "phone": ("call +1 415-555-0132", "phone_number"),
    "street address": ("lives at 42 Marrowind Lane", "street_address"),
    "birth date": ("born on 3 May 1990", "birth_date"),
}


@pytest.mark.parametrize("text", BLOCKED.values(), ids=BLOCKED.keys())
def test_blocked(text):
    scan = RULES.scan(text)
    assert scan.is_blocked, text


@pytest.mark.parametrize("text", ALLOWED.values(), ids=ALLOWED.keys())
def test_allowed(text):
    scan = RULES.scan(text)
    assert not scan.blocked, [finding.describe() for finding in scan.blocked]


@pytest.mark.parametrize(("text", "kind"), REVIEW.values(), ids=REVIEW.keys())
def test_review(text, kind):
    scan = RULES.scan(text)
    assert not scan.blocked and kind in scan.review_kinds()


def test_findings_never_carry_the_value():
    secret = "Zq9!vT4#pL2s"
    scan = RULES.scan(f"line one\nadmin password: {secret}")
    assert scan.is_blocked
    message = scan.blocked_message()
    assert secret not in message and secret not in repr(scan)
    finding = scan.blocked[0]
    assert (finding.line, finding.kind) == (2, "password")


def test_administrators_add_blocked_patterns():
    rules = SensitiveContentRules.from_patterns([("project codename", r"(?i)\bbluebird\b")])
    scan = rules.scan("Project Bluebird ships in May.")
    assert [finding.kind for finding in scan.blocked] == ["custom:project codename"]
    assert "Bluebird" not in scan.blocked_message()


@pytest.mark.parametrize(
    "text",
    [
        "ask_c36487679880218d",
        "ask_a8a4142817261585",
        "commit 4f2a4111111111111111c5b4a3f0123456789abc",
        "uuid 37828224-6310-005a-b2c3-d4e5f6070809",
    ],
    ids=["ask_thread_id_diners", "ask_thread_id_visa", "commit_hash_with_card_run", "uuid_with_card_run"],
)
def test_generated_hex_ids_and_uuids_are_not_blocked_or_redacted(text):
    scan = RULES.scan(text)
    assert not scan.is_blocked, [finding.describe() for finding in scan.blocked]
    redacted, changed = RULES.redact(text)
    assert redacted == text
    assert changed is False


@pytest.mark.parametrize(
    "text",
    [
        "visa4111111111111111",
        "SSN123-45-6789",
        "4111 1111 1111 1111exp 12/27",
        "4111111111111111CVV123",
        "_4111111111111111_",
        "_123-45-6789_",
        "card_4111111111111111",
        "ask_4111111111111111",
        "cc30569309025904",
        "cc36148900647913",
        "card%3d30569309025904",
        "378282246310005a",
        "4222222222222abc",
        "task_c36487679880218d",
    ],
    ids=[
        "prefixed_visa",
        "prefixed_ssn",
        "card_with_exp_suffix",
        "card_with_cvv_suffix",
        "italic_card",
        "italic_ssn",
        "underscore_card",
        "all_digit_id_outside_validated_front_matter",
        "cc_prefixed_14_digit_diners_305",
        "cc_prefixed_14_digit_diners_36",
        "url_encoded_equals_14_digit_diners",
        "15_digit_amex_with_hex_suffix",
        "13_digit_visa_with_hex_suffix",
        "non_ask_16_char_hex_prefix",
    ],
)
def test_real_cards_and_ssns_with_adjacent_letters_or_formatting_remain_blocked(text):
    scan = RULES.scan(text)
    assert scan.is_blocked, text
    redacted, changed = RULES.redact(text)
    assert changed is True
    assert "[REDACTED]" in redacted


def test_telemetry_preview_redacts_card_and_ssn_after_escaped_newlines():
    from custom_agents.telemetry_capture import redact_and_cap_preview

    preview, changed, _raw_bytes = redact_and_cap_preview(
        {"text": "my card\n4111 1111 1111 1111\nand ssn\n123-45-6789 ok"}
    )
    assert changed is True
    assert preview is not None
    assert "4111" not in preview
    assert "123-45-6789" not in preview
    assert preview.count("[REDACTED]") == 2


def test_long_unbroken_card_like_run_is_blocked_in_linear_time():
    import time

    payload = "4111111111111111a" * 4000  # 68 KB unbroken run with a card match every 17 chars
    started = time.perf_counter()
    scan = RULES.scan(payload)
    redacted, changed = RULES.redact(payload)
    elapsed = time.perf_counter() - started
    assert scan.is_blocked
    assert changed is True
    assert "4111111111111111" not in redacted
    assert elapsed < 2.0, f"Bounded hex/UUID check took too long ({elapsed:.2f}s)"
