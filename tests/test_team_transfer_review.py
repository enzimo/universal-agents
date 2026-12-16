"""Reviewed, edited, selective imports and later batches through real stores and HTTP routes."""

from __future__ import annotations

from tests.memory_support import SYSTEM_MEMORY_WRITER
import json

import pytest
from aiohttp.test_utils import TestClient, TestServer

from runtime_settings.instance_config import GatewayInstanceConfig
from custom_agents.schedule_store import ScheduleStore
from storage.gateway_state_repository import create_gateway_state_repository
from storage.pinned_memory_repository import create_pinned_memory_repository
from ua_kernel.transfer.container import TransferReader
from ua_kernel.transfer.crypto import new_key_derivation
from team_transfer.people import PeopleSection
from team_transfer.pinned_memory import PinnedMemorySection
from team_transfer.review import ReviewFiles, prepare_review, text_digest
from team_transfer.review_web import build_review_app
from team_transfer.schedules import SchedulesSection
from team_transfer.service import (
    TransferError,
    export_source,
    export_team,
    import_team,
)
from team_transfer.settings import SettingsSection
from tests.pinned_memory_support import new_instance
from tests.test_team_transfer_schedules import _schedule

PASSPHRASE = "correct horse battery staple"
SECTIONS = (
    SettingsSection(),
    PeopleSection(),
    SchedulesSection(),
    PinnedMemorySection(),
)


@pytest.fixture
def backup(tmp_path):
    path, config = new_instance(tmp_path, "alpha", "team_a")
    config.heartbeat.enabled = False
    config.llm.model_id = "source-model"
    config.save(path)
    people = create_gateway_state_repository(config.state_storage_settings)
    for person, role in (("usr_ana", "owner"), ("usr_ben", "member")):
        people.create_gateway_user(
            canonical_user_id=person, display_name=person, timezone="UTC"
        )
        people.create_team_membership(
            canonical_user_id=person, team_id="team_a", role=role
        )
    store = ScheduleStore(storage_settings=config.manager_storage_settings)
    people.upsert_session(
        session_key="sess_ana",
        owner_canonical_user_id="usr_ana",
        status="active",
        channel_name="telegram",
        user_id="tg-42",
        chat_id="42",
        conversation_id=None,
        last_task_id=None,
        manager_agent_id=None,
    )
    for key in ("sched_first", "sched_second"):
        people.upsert_scheduled_target(
            scheduled_job_id=key,
            session_key="sess_ana",
            conversation_id=f"conv_{key}",
            owner_canonical_user_id="usr_ana",
        )
        if key == "sched_first":
            store.add(
                _schedule(key, "usr_ana", repeat_count=5), remaining_count_override=2
            )
        else:
            store.add(_schedule(key, "usr_ana"))
    memory = create_pinned_memory_repository(config.manager_storage_settings)
    memory.create_coremem(writer=SYSTEM_MEMORY_WRITER, team_id="team_a", fact_text="First fact", capacity=10)
    memory.create_coremem(writer=SYSTEM_MEMORY_WRITER, team_id="team_a", fact_text="Second fact", capacity=10)
    out = tmp_path / "team.uatransfer"
    export_team(
        export_source(path),
        out,
        PASSPHRASE,
        owner_person_id="usr_ana",
        sections=SECTIONS,
        key_derivation=new_key_derivation(opslimit=1, memlimit=8192),
    )
    with TransferReader.open(out, PASSPHRASE) as reader:
        yield reader, tmp_path / "new", tmp_path / "review"


def choose(files, predicate, *, confirm=False):
    files.save(
        files.review.model_copy(
            update={
                "records": [
                    r.model_copy(
                        update={
                            "selected": predicate(r),
                            "confirmed_digest": text_digest(files.text(r))
                            if confirm and r.section == "schedules" and r.file
                            else None,
                        }
                    )
                    for r in files.review.records
                ]
            }
        )
    )


def write_batch(files):
    choices, overrides = files.choices(require_confirmation=True)
    return import_team(
        files.reader,
        files.review.target_root,
        dry_run=False,
        sections=SECTIONS,
        choices=choices,
        overrides=overrides,
        allow_existing=True,
        require_valid=True,
    )


def test_two_edited_batches_preserve_ids_and_do_not_repeat_memories(backup):
    reader, target, directory = backup
    files = prepare_review(reader, target, directory)
    first_memory = next(r for r in files.review.records if r.section == "pinned_memory")
    schedule = next(r for r in files.review.records if r.key == "schedule/sched_first")
    edited = (
        files.text(schedule)
        .replace("Run sched_first", "Send the edited reminder")
        .replace("interval_ms: 3600000", "interval_ms: 7200000")
    )
    (directory / schedule.file).write_text(edited)
    (directory / first_memory.file).write_text("Edited fact")
    choose(
        files,
        lambda r: (
            r.section in {"settings", "people"}
            or r.key in {schedule.key, "scheduled_target/sched_first", first_memory.key, "session/sess_ana"}
        ),
        confirm=True,
    )
    write_batch(files)
    config = GatewayInstanceConfig.load(target / "instance_config.yaml")
    store = ScheduleStore(storage_settings=config.manager_storage_settings)
    assert (
        store.get_scheduled_message("sched_first").payload.problem_statement
        == "Send the edited reminder"
    )
    assert store.get_scheduled_message("sched_first").interval_ms == 7200000
    assert store.get_scheduled_message("sched_second") is None
    memory = create_pinned_memory_repository(config.manager_storage_settings)
    assert [row.fact_text for row in memory.list_unexpired_facts()] == ["Edited fact"]

    choose(
        files,
        lambda r: r.section != "schedules" or r.key in {"schedule/sched_second", "scheduled_target/sched_second"},
        confirm=True,
    )
    write_batch(files)
    assert store.get_scheduled_message("sched_second") is not None
    assert sorted(row.fact_text for row in memory.list_unexpired_facts()) == [
        "Edited fact",
        "Second fact",
    ]
    write_batch(files)
    assert len(memory.list_unexpired_facts()) == 2
    receipt = json.loads(config.layout.team_import_receipt_path.read_text())
    assert receipt["source_mac"] == reader.manifest.mac


def test_editing_a_confirmed_schedule_requires_confirmation_again(backup):
    reader, target, directory = backup
    files = prepare_review(reader, target, directory)
    choose(
        files,
        lambda r: r.section != "schedules" or r.key == "schedule/sched_first",
        confirm=True,
    )
    schedule = next(r for r in files.review.records if r.key == "schedule/sched_first")
    (directory / schedule.file).write_text(
        files.text(schedule).replace("Run sched_first", "Edited later")
    )
    with pytest.raises(TransferError, match="Confirm schedule"):
        write_batch(files)
    assert not target.exists()


def test_schedule_owner_and_provenance_cannot_be_changed_in_markdown(backup):
    reader, target, directory = backup
    files = prepare_review(reader, target, directory)
    schedule = next(r for r in files.review.records if r.key == "schedule/sched_first")
    (directory / schedule.file).write_text(
        files.text(schedule).replace(
            "canonical_user_id: usr_ana", "canonical_user_id: usr_ben"
        )
    )
    with pytest.raises(TransferError, match="cannot change payload_meta"):
        files.edited_record(schedule)


@pytest.mark.asyncio
async def test_browser_requires_private_token_and_validated_exact_review(backup):
    reader, target, directory = backup
    files = prepare_review(reader, target, directory)
    token = "private-test-token"
    async with TestClient(TestServer(build_review_app(files, token))) as client:
        assert (await client.get("/api/review")).status == 403
        headers = {"X-Transfer-Token": token}
        state = await client.get("/api/review", headers=headers)
        assert state.headers["Cache-Control"] == "no-store"
        public = await state.json()
        assert "Schedule review" in json.dumps(public)
        assert (
            next(r for r in public["records"] if r["key"] == "schedule/sched_first")[
                "remaining_count"
            ]
            == 2
        )
        for r in files.review.records:
            response = await client.post(
                "/api/record",
                headers=headers,
                json={
                    "section": r.section,
                    "key": r.key,
                    "selected": r.section in {"settings", "people"}
                    or r.key in {"schedule/sched_first", "scheduled_target/sched_first", "session/sess_ana"},
                    "confirmed": r.key == "schedule/sched_first",
                    "text": files.text(r),
                },
            )
            assert response.status == 200, await response.text()
        validated = await client.post("/api/validate", headers=headers, json={})
        assert validated.status == 200, await validated.text()
        result = await validated.json()
        assert result["valid"]
        bad = await client.post(
            "/api/import", headers=headers, json={"digest": "wrong"}
        )
        assert bad.status == 400 and not target.exists()
        schedule = next(
            r for r in files.review.records if r.key == "schedule/sched_first"
        )
        original = files.text(schedule)
        (directory / schedule.file).write_text(
            original + "\nChanged in an external editor.\n"
        )
        changed = await client.post(
            "/api/import", headers=headers, json={"digest": result["digest"]}
        )
        assert changed.status == 400 and not target.exists()
        (directory / schedule.file).write_text(original)
        applied = await client.post(
            "/api/import", headers=headers, json={"digest": result["digest"]}
        )
        assert applied.status == 200, await applied.text()
        assert (target / "instance_config.yaml").is_file()


def test_review_paths_and_source_are_bound_to_the_backup(backup):
    reader, target, directory = backup
    files = prepare_review(reader, target, directory)
    raw = files.review.model_dump(mode="json")
    editable = next(r for r in raw["records"] if r["file"])
    editable["file"] = "../../outside"
    (directory / "review.json").write_text(json.dumps(raw))
    with pytest.raises(TransferError, match="file path does not match"):
        ReviewFiles.open(reader, directory)


@pytest.mark.asyncio
async def test_a_closed_review_session_refuses_every_later_step_with_its_reason(backup, caplog):
    """Each of the four steps checks the closed mark, not only the save.

    Onboarding's Import closes a replaced opening's session (``ReviewSession.close``) so
    nothing it accepted earlier writes into, validates or imports the newer review. Through
    the page only a late save can still reach a closed session today, but the rule is the
    shared class's, so each step is checked here on its own.
    """
    import logging
    import re

    from team_transfer.review_session import ReviewApplyV1, ReviewSession, ReviewUpdateV1
    from team_transfer.sections import DestinationChoices

    reader, target, directory = backup
    files = prepare_review(reader, target, directory)
    session = ReviewSession(files)
    record = next(row for row in files.review.records if row.key == "schedule/sched_first")
    saved_review = (directory / "review.json").read_bytes()
    saved_text = files.text(record)
    reason = "This review was closed because the export was opened again."
    await session.close(reason)

    steps = {
        "update": lambda: session.update(ReviewUpdateV1(
            section=record.section, key=record.key, selected=not record.selected,
            text=saved_text + "\n")),
        "set_destination": lambda: session.set_destination(
            DestinationChoices(secrets_source="environment")),
        "validate": session.validate,
        "apply": lambda: session.apply(ReviewApplyV1(digest="any")),
    }
    caplog.set_level(logging.WARNING, logger="team_transfer.review_session")
    for step, call in steps.items():
        caplog.clear()
        with pytest.raises(TransferError, match=re.escape(reason)):
            await call()
        assert f"event=team_transfer_review_step_after_close step={step} " in caplog.text

    assert (directory / "review.json").read_bytes() == saved_review
    assert files.text(record) == saved_text
    assert session.destination is None
    assert not (target / "instance_config.yaml").exists()
