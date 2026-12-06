from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from custom_messages.contracts.access_v2 import ChangeApprovalMode, ChangeApprovalRecordV1

from custom_agents.team_composition import (
    TeamCompositionConfig,
    write_generated_agent_bundle,
)
from runtime_settings.instance_layout import InstanceLayout


def test_change_approval_record_refuses_a_request_id_for_agreement() -> None:
    with pytest.raises(ValidationError, match="Only a person's approval names an access request"):
        ChangeApprovalRecordV1(
            mode=ChangeApprovalMode.AGREEMENT,
            approved_by="agreement",
            approved_at_utc=datetime(2026, 7, 21, 12, tzinfo=timezone.utc),
            access_request_id="access_req_test",
        )


def test_generated_agent_bundle_requires_overwrite(tmp_path: Path) -> None:
    composition = TeamCompositionConfig()
    kwargs = {
        "control_dir": InstanceLayout.at(tmp_path).control_dir,
        "config": composition,
        "agent_type": "PlanningCriticAgent",
        "template_name": "TaskSpecialistTemplate",
        "params": {"display_name": "Planning Critic"},
    }

    write_generated_agent_bundle(**kwargs)

    with pytest.raises(FileExistsError):
        write_generated_agent_bundle(**kwargs)
