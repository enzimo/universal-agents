"""Check that the broker card script and Python policy share the same iframe sandbox tokens.

The JavaScript unit tests (``broker_card_bridge.test.mjs`` and
``broker_card.test.mjs``) run directly under ``node --test`` in the
``photon-sidecar`` CI job (.github/workflows/tests.yml).
"""

from pathlib import Path


def test_the_chat_frame_uses_the_brokers_sandbox_tokens():
    """One sandbox for the card view's own policy and Web Chat's iframe (secure_tools.broker_pages)."""

    from secure_tools.broker_pages import CARD_COLOR_MODE_PARAM, CARD_FRAME_SANDBOX

    module = (Path(__file__).parents[1] / "assistant_gateway/onboarding_web/assets/broker_card.mjs").read_text()
    assert f'export const CARD_FRAME_SANDBOX = "{CARD_FRAME_SANDBOX}";' in module
    assert f'export const CARD_COLOR_MODE_PARAM = "{CARD_COLOR_MODE_PARAM}";' in module
