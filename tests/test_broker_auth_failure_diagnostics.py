"""Exercise the real process monitor without contacting an OAuth provider."""

import logging
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

from secure_tool_broker.auth_flows import (
    BrokerAuthSession,
    GoogleWebAuthFlow,
    _monitor_web_auth_process,
)


def test_google_auth_email_mismatch_after_redirect_never_finalizes(monkeypatch, caplog):
    now = datetime.now(timezone.utc)
    session = BrokerAuthSession(
        provider="google",
        method="web",
        created_at=now,
        expires_at=now + timedelta(minutes=15),
        state={"status": "pending", "email": "new@example.com"},
    )
    output = (
        "Paste redirect URL (Enter or Ctrl-D): "
        "authorized as old@example.com, expected new@example.com"
    )
    session.process = subprocess.Popen(
        [sys.executable, "-c", f"import sys; sys.stdin.readline(); sys.stderr.write({output!r}); sys.exit(1)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def unexpected_finalize(*args):
        pytest.fail("A mismatched account must never verify or persist credentials")

    monkeypatch.setattr("secure_tool_broker.auth_flows._finalize_google_web_auth", unexpected_finalize)
    GoogleWebAuthFlow._submit_redirect_url(
        session, "http://localhost:1234/?code=private-auth-code&state=private-state"
    )
    _monitor_web_auth_process(session=session, timeout_seconds=5, logger=logging.getLogger(__name__))

    assert session.state["status"] == "error"
    assert session.state["email"] == "new@example.com"
    assert session.state["auth_stage"] == "authorization_code_exchange"
    assert session.state["failure_reason"] == "account_email_mismatch"
    assert "email shown after 'authorized as'" in session.state["error"]
    for private_value in ("old@example.com", "new@example.com", "private-auth-code", "private-state"):
        assert private_value not in caplog.text
