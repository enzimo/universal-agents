"""The credentials onboarding's Import leaves for the first start (``team_transfer.credential_handover``).

The archive is a real transfer file whose credential section a stand-in
broker wrote; storing goes through a replaced ``import_credential_bundle``, so
these tests cover waiting for the broker, refusals and the file's lifetime.
The whole path through a real broker is in ``test_onboarding_team_import``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from storage.access_repository import AccessRepository
from team_transfer import broker_credentials, credential_handover
from team_transfer.broker_credentials import BrokerCredentialsSection, CredentialImportReport
from ua_kernel.transfer.container import TransferReader
from team_transfer.credential_handover import (
    import_handed_over_credentials,
    read_credential_handover,
    write_credential_handover,
)
from ua_kernel.transfer.crypto import new_key_derivation
from ua_kernel.transfer.errors import TransferError
from team_transfer.service import export_source, export_team
from tests.pinned_memory_support import new_instance

PASSPHRASE = "correct horse battery staple"
TEAM = "team_a"
KEY = "person:usr_ana/stored_value/github.sign_in"


@pytest.fixture
def handed_over(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A destination instance holding a hand-over file written from a real export."""

    def export_reply(_endpoint, _route, _payload):
        return {
            "schema_version": BrokerCredentialsSection.schema_version,
            "ciphertext_b64": "c2VhbGVkIGNyZWRlbnRpYWxz",
            "record_count": 1,
            "index": [{"key": KEY, "owner": {"kind": "person", "owner_id": "usr_ana"}}],
        }

    monkeypatch.setattr(broker_credentials, "call_broker", export_reply)
    monkeypatch.setattr(broker_credentials, "broker_endpoint", lambda *_args: None)
    monkeypatch.setattr(broker_credentials, "_people", lambda _source: ["usr_ana"])
    old_path, _old = new_instance(tmp_path, "alpha", TEAM)
    out = tmp_path / "team.uatransfer"
    export_team(
        export_source(old_path),
        out,
        PASSPHRASE,
        owner_person_id="usr_ana",
        sections=(BrokerCredentialsSection(),),
        key_derivation=new_key_derivation(opslimit=1, memlimit=8192),
    )
    config_path, config = new_instance(tmp_path, "new", TEAM)
    with TransferReader.open(out, PASSPHRASE) as reader:
        path = write_credential_handover(reader, config.layout, [KEY])
    return config_path, config, path


def _report(*outcomes: dict) -> CredentialImportReport:
    return CredentialImportReport(outcomes=list(outcomes), notified=[])


def test_the_file_is_private_and_holds_no_passphrase(handed_over) -> None:
    _config_path, _config, path = handed_over

    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert PASSPHRASE not in path.read_text()
    bundle, selected = read_credential_handover(path)
    assert selected == [KEY] and bundle.ciphertext == b"sealed credentials"


def test_a_changed_file_is_refused(handed_over) -> None:
    _config_path, _config, path = handed_over
    value = json.loads(path.read_text())
    value["ciphertext_b64"] = "b3RoZXIgYnl0ZXM="
    path.write_text(json.dumps(value))

    with pytest.raises(TransferError, match="do not match their export"):
        read_credential_handover(path)


def test_retry_preserves_completed_outcomes_and_only_resends_retryable_records(handed_over, monkeypatch) -> None:
    config_path, _config, path = handed_over
    completed = "team/model_key/https://api.example/v1"
    value = json.loads(path.read_text())
    value["selected_keys"] = [KEY, completed]
    path.write_text(json.dumps(value))
    attempts = []

    def store(_bundle, _config_path, *, selected_keys):
        attempts.append(selected_keys)
        if len(attempts) == 1:
            return _report(
                {"key": completed, "imported": True, "owner": {"kind": "team", "owner_id": TEAM}},
                {"key": KEY, "imported": False, "retryable": True, "reason": "temporary store failure",
                 "owner": {"kind": "person", "owner_id": "usr_ana"}},
            )
        return _report({"key": KEY, "imported": True, "owner": {"kind": "person", "owner_id": "usr_ana"}})

    monkeypatch.setattr(credential_handover, "import_credential_bundle", store)
    report = import_handed_over_credentials(str(config_path), retry_delays=(0.0, 0.0))

    assert report is not None and {r["key"] for r in report.outcomes} == {completed, KEY}
    assert all(r["imported"] for r in report.outcomes)
    assert attempts == [[KEY, completed], [KEY]]
    assert not path.exists()


def test_f15_exhausted_retryable_handover_notice_says_next_start_retries_automatically(
    handed_over, monkeypatch
) -> None:
    """F15: when retryable link/store failures exhaust the retry window, the exporter notice says the next start retries automatically."""

    from secure_tool_broker.credential_transfer import EXPIRED_BEFORE_IMPORT_LINK_RETRY_REASON

    config_path, config, path = handed_over
    monkeypatch.setattr(
        credential_handover,
        "import_credential_bundle",
        lambda *_args, **_kwargs: _report(
            {
                "key": KEY,
                "imported": False,
                "retryable": True,
                "reason": EXPIRED_BEFORE_IMPORT_LINK_RETRY_REASON,
                "owner": {"kind": "person", "owner_id": "usr_ana"},
            }
        ),
    )

    with pytest.raises(TransferError, match="next start tries again"):
        import_handed_over_credentials(str(config_path), retry_delays=(0.0,), sleep=lambda _s: None)

    assert path.exists()
    [(notice, _read)] = AccessRepository(config.manager_storage_settings).notices_for(
        TEAM, person_id="usr_ana", roles=()
    )
    assert "import it again" not in notice.summary.lower()
    assert "next start retries" in notice.summary.lower()


def test_corrupted_base64_in_handover_raises_transfer_error(handed_over) -> None:
    _config_path, _config, path = handed_over
    for field_name in ("ciphertext_b64", "encryption_key_b64"):
        raw = json.loads(path.read_text(encoding="utf-8"))
        bad_path = path.with_name(f"bad-{field_name}.json")
        raw[field_name] = "%%%not-valid-base64%%%"
        bad_path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(TransferError, match="cannot be decoded"):
            read_credential_handover(bad_path)
