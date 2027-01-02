"""An agent process loads LiteLLM and SymPy only when it uses them."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from custom_agents.litellm_runtime import settings_use_litellm

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_fresh_process(code: str) -> dict:
    """Run ``code`` in a new interpreter; it reports with one line of JSON."""

    environment = {key: value for key, value in os.environ.items() if key != "LITELLM_LOCAL_MODEL_COST_MAP"}
    finished = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        cwd=REPO_ROOT,
        env={**environment, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert finished.returncode == 0, finished.stderr[-4000:]
    return json.loads(finished.stdout.strip().splitlines()[-1])


AGENT_IMPORTS = """
import json, os, sys
import strands_main
import runtime_wiring
runtime_wiring.wire_agent_ports()
import custom_agents.strands_team
import custom_tools.registry
loaded = lambda: {name: name in sys.modules for name in ("litellm", "sympy")}
"""


def test_an_agent_that_uses_another_provider_never_loads_litellm_or_sympy() -> None:
    report = run_fresh_process(
        AGENT_IMPORTS
        + """
from custom_agents.context_cache_diagnostics import compute_cache_cost_telemetry
from custom_agents.prompt_caching import build_cache_config
from custom_agents.strands_model_factory import StrandsModelFactoryConfig, build_strands_model
built = []
for provider, model_id, extra in (
    ("openai", "gpt-5.2", {}),
    ("anthropic", "claude-sonnet-4-5", {}),
    ("litellm", "gpt-5.2", {"litellm_api_mode": "responses", "litellm_api_base": "http://127.0.0.1:9/v1"}),
):
    model = build_strands_model(StrandsModelFactoryConfig(provider=provider, model_id=model_id, **extra))
    build_cache_config(provider=provider, model_id=model_id, cache_key="k", model=model,
                       litellm_api_mode=extra.get("litellm_api_mode", "chat_completions"))
    built.append(type(model).__name__)
cost = compute_cache_cost_telemetry(
    provider="openai", model_id="gpt-4o", input_tokens=1000, output_tokens=10, total_tokens=1010,
    cache_read_tokens=0, cache_write_tokens=0)
print(json.dumps({**loaded(), "built": len(built), "priced": any(k.endswith("_usd") and v for k, v in cost.items())}))
"""
    )
    # Pricing a turn reads a table from the LiteLLM package without loading the library.
    assert report == {"litellm": False, "sympy": False, "built": 3, "priced": True}


def test_a_litellm_model_built_later_loads_the_library_with_its_own_catalog() -> None:
    report = run_fresh_process(
        AGENT_IMPORTS
        + """
from custom_agents.litellm_runtime import use_bundled_litellm_catalog
from custom_agents.strands_model_factory import StrandsModelFactoryConfig, build_strands_model
use_bundled_litellm_catalog()
before = loaded()["litellm"]
build_strands_model(StrandsModelFactoryConfig(
    provider="litellm", model_id="gpt-5.2", litellm_api_base="http://127.0.0.1:9/v1"))
print(json.dumps({"before": before, "after": loaded()["litellm"],
                  "catalog": os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP")}))
"""
    )
    assert report == {"before": False, "after": True, "catalog": "true"}


def test_the_first_calculation_loads_sympy() -> None:
    report = run_fresh_process(
        """
import json, sys
from custom_tools.calculator import calculator
before = "sympy" in sys.modules
answer = json.loads(calculator(expression="sin(pi/6)")["content"][0]["text"])
print(json.dumps({"before": before, "after": "sympy" in sys.modules, "result": answer["result"]}))
"""
    )
    assert report == {"before": False, "after": True, "result": "1/2"}


LITELLM_CHAT = {"model_provider": "litellm", "litellm_api_mode": "chat_completions"}
OPENAI = {"model_provider": "openai", "litellm_api_mode": "chat_completions"}
CHAT_FALLBACK = {"provider": "litellm", "model_id": "m"}


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (LITELLM_CHAT, True),
        ({"model_provider": " LiteLLM "}, True),
        ({**LITELLM_CHAT, "litellm_api_mode": "responses"}, False),
        (OPENAI, False),
        ({"model_provider": "openai-codex"}, False),
        ({}, False),
        ({**OPENAI, "compaction_model_provider": "litellm"}, True),
        ({**OPENAI, "system1": {"enabled": "auto", "provider": "litellm", "model_id": "m"}}, True),
        ({**OPENAI, "system1": {"enabled": "auto", "provider": None, "model_id": "m"}}, False),
        ({**OPENAI, "system1": {"enabled": "off", "provider": "litellm", "model_id": "m"}}, False),
        ({**OPENAI, "system1": {"enabled": "auto", "provider": "litellm", "model_id": None}}, False),
        ({**OPENAI, "llm_failover": {"enabled": True, "fallbacks": [CHAT_FALLBACK]}}, True),
        ({**OPENAI, "llm_failover": {"enabled": True, "fallbacks": [{**CHAT_FALLBACK, "litellm_api_mode": "responses"}]}}, False),
        ({**OPENAI, "llm_failover": {"enabled": False, "fallbacks": [CHAT_FALLBACK]}}, False),
    ],
)
def test_which_settings_load_litellm_at_startup(settings: dict, expected: bool) -> None:
    assert settings_use_litellm(settings) is expected
