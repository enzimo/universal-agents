from __future__ import annotations

import logging

import pytest

from custom_agents.memory_graph_embedding_profile_runtime import (
    build_embedding_profile_spec,
    ensure_memory_graph_embedding_profile,
)
from storage.config import resolve_storage_settings
from storage.memory_graph_repository import create_memory_graph_repository


def test_ensure_memory_graph_embedding_profile_raises_on_mismatch(tmp_path):
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "task_history.db")}}
    )
    repo = create_memory_graph_repository(settings, logger=logging.getLogger("test"))
    ensure_memory_graph_embedding_profile(
        repository=repo,
        profile_spec=build_embedding_profile_spec({"provider": "local"}),
        logger=logging.getLogger("test"),
    )

    with pytest.raises(Exception, match="embedding profile mismatch"):
        ensure_memory_graph_embedding_profile(
            repository=repo,
            profile_spec=build_embedding_profile_spec(
                {
                    "provider": "openai_compatible",
                    "model_id": "pplx-embed-v1-0.6b",
                    "api_base": "https://embeddings.example.com/v1",
                }
            ),
            logger=logging.getLogger("test"),
        )


def test_startup_retires_eager_memory_graph_probe_and_preflight() -> None:
    """UniversalAgent and launch_headless no longer perform eager memory-graph DB opens or embedding probes."""
    import custom_agents.strands_agent as strands_agent_mod
    import docker.launch_headless as launch_headless_mod

    assert not hasattr(strands_agent_mod.UniversalAgent, "_probe_memory_graph_embedding_backend")
    assert not hasattr(strands_agent_mod.UniversalAgent, "_mark_memory_graph_degraded")
    assert not hasattr(launch_headless_mod, "validate_memory_graph_embedding_preflight")
