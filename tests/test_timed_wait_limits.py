"""How long a task may pause itself: the operator's two limits, checked once and carried to every agent.

``agent.max_wait_minutes_without_approval`` (``wait``) and
``agent.max_wait_minutes_with_approval`` (``long_wait``, after a person's
approval) live in config.yaml and instance_config.yaml
(``runtime_settings.timed_waits``). A configuration that breaks their rules
refuses to load; agents cannot stage a change to them.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from runtime_settings.instance_config import GatewayInstanceConfig
from custom_agents.runtime_settings_service import operator_only_runtime_setting_reason
from runtime_settings.agents import AgentRuntimeDefaultsSettings
from runtime_settings.timed_waits import WAIT_MINUTES_CEILING, TimedWaitLimits


def _instance(tmp_path: Path) -> GatewayInstanceConfig:
    return GatewayInstanceConfig.create(
        instance_name="waits", instance_root=str(tmp_path / "instance"), team_id="team_waits", timezone="UTC"
    )


@pytest.mark.parametrize(
    ("without", "with_", "message"),
    [
        (20, 1441, "less than or equal to 1440"),
        (1441, 1440, "less than or equal to 1440"),
        (30, 25, "must be at least agent.max_wait_minutes_without_approval (30)"),
        (0, 1440, "greater than or equal to 1"),
    ],
)
def test_a_configuration_that_breaks_the_rules_refuses_to_load(tmp_path: Path, without, with_, message) -> None:
    with pytest.raises(ValidationError, match=message.replace("(", r"\(").replace(")", r"\)")):
        AgentRuntimeDefaultsSettings(max_wait_minutes_without_approval=without, max_wait_minutes_with_approval=with_)

    config = _instance(tmp_path)
    data = config.to_yaml_dict()
    data["agent"].update(max_wait_minutes_without_approval=without, max_wait_minutes_with_approval=with_)
    with pytest.raises(ValidationError):
        GatewayInstanceConfig.model_validate(data)


def test_timed_wait_limits_enforces_the_24_hour_ceiling_directly() -> None:
    with pytest.raises(ValidationError, match=r"a task may wait at most 1440 minutes \(24 hours\) in total"):
        TimedWaitLimits(without_approval=20, with_approval=WAIT_MINUTES_CEILING + 1)


@pytest.mark.parametrize("path", ["agent.max_wait_minutes_without_approval", "agent.max_wait_minutes_with_approval"])
def test_agents_cannot_stage_a_change_to_the_limits(path: str) -> None:
    reason = operator_only_runtime_setting_reason(path)

    assert reason is not None and "only the operator" in reason
