"""Load LiteLLM only in processes that call it, with the model catalog shipped in this release.

Importing LiteLLM adds about 200 MiB and more than a second to a process. Only
its Chat Completions mode uses the library; every other provider, and the
Responses mode of the ``litellm`` provider, has its own client.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
import time
from collections.abc import Iterable, Mapping
from types import ModuleType
from typing import Any

from ua_kernel.model_request_options import (
    LITELLM_API_MODE_CHAT_COMPLETIONS,
    normalize_litellm_api_mode,
    normalize_model_provider,
)

_LOGGER = logging.getLogger(__name__)
_LOCAL_CATALOG_ENV = "LITELLM_LOCAL_MODEL_COST_MAP"
_LITELLM_PROVIDER = "litellm"


def use_bundled_litellm_catalog() -> None:
    """Make any later import of LiteLLM read the model catalog in its package.

    Without this LiteLLM downloads its catalog while it is imported, and the
    download's retry thread can race the library's own imports when the network
    is unavailable. The agent entry point calls this before it starts workers,
    so LiteLLM can be loaded safely at any later time. Provider calls and
    explicit metadata lookups remain live.
    """

    if os.environ.get(_LOCAL_CATALOG_ENV, "").lower() != "true":
        os.environ[_LOCAL_CATALOG_ENV] = "true"
        _LOGGER.info(
            "Using LiteLLM's bundled model catalog. "
            "event=litellm_bundled_catalog_selected"
        )


def initialize_litellm() -> ModuleType:
    """Return the LiteLLM library, loading it when this process has not needed it before."""

    use_bundled_litellm_catalog()
    first_use = "litellm" not in sys.modules
    started = time.monotonic()
    module = importlib.import_module("litellm")
    if first_use:
        _LOGGER.info(
            "Loaded the LiteLLM library. event=litellm_loaded seconds=%.2f",
            time.monotonic() - started,
        )
    return module


def _routes(settings: Mapping[str, Any]) -> Iterable[tuple[Any, Any]]:
    """Every provider and request mode the settings can send a model call to without a change."""

    provider, api_mode = settings.get("model_provider"), settings.get("litellm_api_mode")
    yield provider, api_mode
    # These two use the agent's own request mode.
    yield settings.get("compaction_model_provider"), api_mode
    system1 = settings.get("system1")
    if isinstance(system1, Mapping) and system1.get("model_id") and system1.get("enabled") != "off":
        yield system1.get("provider") or provider, api_mode
    failover = settings.get("llm_failover")
    if isinstance(failover, Mapping) and failover.get("enabled"):
        for fallback in failover.get("fallbacks") or ():
            if isinstance(fallback, Mapping):
                yield fallback.get("provider") or fallback.get("model_provider"), fallback.get("litellm_api_mode")


def settings_use_litellm(settings: Mapping[str, Any]) -> bool:
    """Return whether an agent with these resolved settings can call a model through the LiteLLM library.

    True for its main model and for the compaction, System 1 and failover
    models, so that a switch to one of them does not stop the agent for the
    second the import takes. A model chosen later (a person's own model, a
    changed setting) loads the library when that model is built.
    """

    return any(
        normalize_model_provider(provider) == _LITELLM_PROVIDER
        and normalize_litellm_api_mode(api_mode) == LITELLM_API_MODE_CHAT_COMPLETIONS
        for provider, api_mode in _routes(settings)
        if provider
    )
