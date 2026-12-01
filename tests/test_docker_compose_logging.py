"""Verify docker-compose.yml bounds local container log growth for every service."""

from __future__ import annotations

from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SERVICES = ("ua", "searxng", "valkey-searxng", "crawl4ai")


def test_docker_compose_caps_json_file_logs_for_all_services() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert isinstance(compose, dict)
    services = compose.get("services")
    assert isinstance(services, dict)
    assert set(EXPECTED_SERVICES).issubset(services.keys())

    for name in EXPECTED_SERVICES:
        service = services[name]
        assert isinstance(service, dict), f"service {name} must be a mapping"
        logging_cfg = service.get("logging")
        assert isinstance(logging_cfg, dict), f"service {name} must configure logging"
        assert logging_cfg.get("driver") == "json-file", f"service {name} must use json-file driver"
        options = logging_cfg.get("options")
        assert isinstance(options, dict), f"service {name} logging must configure options"
        assert options.get("max-size") == "50m", f"service {name} max-size must be 50m"
        assert options.get("max-file") == "5", f"service {name} max-file must be 5"
