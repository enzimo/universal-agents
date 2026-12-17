"""The operator's tool allow and block lists name real tool functions (runtime_settings.agents.check_tool_names).

The lists match exact function names. A misspelled or renamed entry used to
match nothing: a block list quietly stopped blocking and an allow list quietly
hid a tool. Loading settings now refuses such an entry and names it.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from runtime_settings.agents import AgentRuntimeDefaultsSettings, AgentRuntimeOverrideSettings


@pytest.mark.parametrize("model", [AgentRuntimeDefaultsSettings, AgentRuntimeOverrideSettings])
@pytest.mark.parametrize("field", ["tool_allowlist", "tool_blocklist"])
def test_a_name_that_is_no_tool_function_is_refused(model, field) -> None:
    with pytest.raises(ValidationError, match=rf"agent\.{field} names delete_everything, shel, which are not a tool function"):
        model(**{field: ["shell", "shel", "delete_everything"]})


def test_the_instance_configuration_refuses_it_at_load(tmp_path) -> None:
    from runtime_settings.instance_config import GatewayInstanceConfig

    config = GatewayInstanceConfig.create(
        instance_name="tool-lists", instance_root=str(tmp_path / "instance"), team_id="team_lists", timezone="UTC"
    )
    path = config.save(tmp_path / "instance" / "instance_config.yaml")
    path.write_text(path.read_text().replace("tool_blocklist: []", "tool_blocklist:\n  - create_usermem_old"))

    with pytest.raises(ValidationError, match="create_usermem_old, which is not a tool function"):
        GatewayInstanceConfig.load(path)
