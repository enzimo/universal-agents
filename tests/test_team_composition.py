from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from custom_messages.contracts.access_v2 import ChangeApprovalMode, ChangeApprovalRecordV1

from custom_agents.team_composition import (
    TeamCompositionConfig,
    validate_agent_type_name,
    write_generated_agent_bundle,
)
from custom_messages.contracts.generated_agent_v1 import validate_stored_agent_type_name
from ua_kernel.instance_layout import InstanceLayout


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


def test_validate_agent_type_name_allows_25_chars_and_refuses_26_chars(caplog) -> None:
    import logging

    from custom_messages.contracts.generated_agent_v1 import GeneratedAgentProvisioningRecordV1

    assert validate_agent_type_name("BackgroundOperationsAgent") == "BackgroundOperationsAgent"
    with pytest.raises(ValueError, match="3-25"):
        validate_agent_type_name("BackgroundOperationsAgents")

    # Historical stored provisioning receipts for removed 0.9 specialists (>25 chars)
    # remain readable with a once-per-type warning rather than failing validation after upgrade.
    from custom_agents import team_composition as team_composition_module

    historical_name = "HistoricalRemovedSpecialistAgent"
    team_composition_module._LOGGED_OVER_CAP_STORED_AGENT_TYPES.discard(historical_name)
    with pytest.raises(ValueError, match="3-64"):
        validate_stored_agent_type_name("1invalid")

    with caplog.at_level(logging.WARNING, logger="custom_agents.team_composition"):
        assert validate_stored_agent_type_name(historical_name) == historical_name
        record = GeneratedAgentProvisioningRecordV1(
            provisioning_id="generated_agent_provisioning_hist",
            change_id="generated_agent_hist_1",
            plan_digest="a" * 64,
            status="rolled_back",
            agent_type=historical_name,
            team_id="team_hist",
            owner_canonical_user_id="usr_owner",
            actor_principal_id="agent_lead",
            default_tools=("fn:schedules",),
            catalog_sha256="b" * 64,
            approval=ChangeApprovalRecordV1(
                mode=ChangeApprovalMode.AGREEMENT,
                approved_by="agreement",
                approved_at_utc=datetime(2026, 7, 21, 12, tzinfo=timezone.utc),
            ),
            created_at_utc=datetime(2026, 7, 21, 12, tzinfo=timezone.utc),
            applied_at_utc=datetime(2026, 7, 21, 12, tzinfo=timezone.utc),
            rolled_back_at_utc=datetime(2026, 7, 21, 13, tzinfo=timezone.utc),
        )
    assert record.agent_type == historical_name
    assert caplog.text.count("event=stored_agent_type_over_cap") == 1
    assert f"agent_type={historical_name}" in caplog.text
    assert f"'{historical_name}'" not in caplog.text
