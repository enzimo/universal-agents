"""Conformance tests for service-scoped runtime configuration manifests."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from runtime_settings.instance_config import GatewayInstanceConfig
from runtime_hosting.manifests import RUNTIME_MANIFEST_FILENAMES, GatewayRuntimeManifestV1
from runtime_hosting.manifest_rendering import render_runtime_manifests


def _config(tmp_path) -> GatewayInstanceConfig:
    return GatewayInstanceConfig.create(
        instance_name="manifest-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_manifest",
        timezone="UTC",
    )


def test_runtime_manifests_are_deterministic_scoped_and_secret_free(tmp_path) -> None:
    config = _config(tmp_path)
    first = render_runtime_manifests(config)
    second = render_runtime_manifests(config)

    assert [item.model_dump(mode="json") for item in first] == [
        item.model_dump(mode="json") for item in second
    ]
    assert {item.service for item in first} == set(RUNTIME_MANIFEST_FILENAMES)
    rendered = json.dumps([item.model_dump(mode="json") for item in first])
    assert "NATS_PASSWORD" not in rendered
    assert "nats_password" not in rendered
    assert "llm" not in first[1].model_dump(mode="json")
    assert "interactive_apps" not in first[2].model_dump(mode="json")
    # Execution artifacts and runs come from the derived instance layout.
    controller = next(item for item in first if item.service == "execution_controller")
    assert controller.artifact_store_path == str(config.layout.execution_artifacts_dir)
    assert controller.run_path == str(config.layout.execution_runs_dir)


def test_runtime_manifest_rejects_content_drift(tmp_path) -> None:
    manifest = render_runtime_manifests(_config(tmp_path))[0]
    payload = manifest.model_dump(mode="json")
    payload["instance_name"] = "tampered"

    with pytest.raises(ValidationError, match="content_sha256"):
        GatewayRuntimeManifestV1.model_validate(payload)


def test_render_activity_collector_postgres_manifest_without_env_dsn(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C82(e): Rendering a Postgres activity_collector manifest needs no DSN in os.environ."""
    from runtime_hosting.manifest_rendering import render_activity_collector_runtime_manifest

    monkeypatch.delenv("POSTGRES_DSN", raising=False)
    monkeypatch.delenv("POSTGRES_DSN_FILE", raising=False)
    monkeypatch.delenv("ACTIVITY_COLLECTOR_POSTGRES_DSN", raising=False)
    monkeypatch.delenv("ACTIVITY_COLLECTOR_POSTGRES_DSN_FILE", raising=False)

    config = _config(tmp_path)
    config.activity_collector.storage.backend = "postgres"
    config.activity_collector.storage.postgres.dsn = ""

    manifest = render_activity_collector_runtime_manifest(config)
    assert manifest.storage.backend == "postgres"
    assert manifest.storage.postgres_dsn is not None
    assert manifest.storage.postgres_dsn.env_var == "ACTIVITY_COLLECTOR_POSTGRES_DSN"
