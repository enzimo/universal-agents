"""An announced exit is recognised when the team lead's connection is down at the time (nats-server 2.15.1).

The worker's host writes its agent record as exiting, closes the session (the team services
re-sign it with its end and delete the placement) and removes the record, within a few
milliseconds. UA1_AGENTS keeps one value per key, so a reader that was not connected at that
moment sees only the deletion. The lead's reader still learns the worker left for good from the
closed session (``custom_transport.protocol1.team_agents``), and fails the subtask it sent to
the worker's own mailbox that nobody took (``custom_agents.team_directory``). Control: the same
exit with the connection up. Moved into the suite from the review's probe (FAIL-2).

A restarted lead learns of the exit from its first reading of the view, which tells nobody; it
fails the subtask through its own check once it restored its saved work, also when that is after
the view was read (F2). And with the lead's real delegated-task records and the team's real work
stream, only the subtask nobody took is withdrawn and failed (F5).
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace

import nats
import pytest

from custom_agents import agent_requests
from custom_agents.agent_host import (
    LEAD_HOST_RUNTIME,
    AgentProcessHost,
    lead_host_profile,
    report_restored_work,
    startup_agent_host_profile,
)
from custom_agents.live_controls import LIVE_CONTROL_HANDLERS
from custom_transport.protocol1.host_runtime import TEAM_SERVICES_RUNTIME, MessageHost
from team_services.process import serve_team
from team_services.profile import team_services_profile
from tests.test_live_agent_controls import DEFINITION, WORKER_RUNTIME, _until, stand_in
from tests.test_live_team_services import TEAM, broker, connect, installation  # noqa: F401 - broker is a fixture
from ua_kernel.instance_layout import InstanceLayout

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]


class _Proxy:
    """A TCP proxy to the broker whose connections can be cut, and refused for a while."""

    def __init__(self, target_host: str, target_port: int) -> None:
        self.target = (target_host, target_port)
        self.open: list[asyncio.StreamWriter] = []
        self.refusing = False

    async def start(self) -> str:
        self.server = await asyncio.start_server(self._client, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        return f"nats://127.0.0.1:{port}"

    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self.refusing:
            writer.close()
            return
        up_reader, up_writer = await asyncio.open_connection(*self.target)
        self.open += [writer, up_writer]

        async def pump(source: asyncio.StreamReader, target: asyncio.StreamWriter) -> None:
            try:
                while data := await source.read(65536):
                    target.write(data)
                    await target.drain()
            except Exception:
                pass
            finally:
                target.close()

        await asyncio.gather(pump(reader, up_writer), pump(up_reader, writer))

    def cut(self) -> None:
        self.refusing = True
        for writer in self.open:
            writer.transport.abort()
        self.open.clear()


async def _exit_while(broker_url: str, tmp_path: Path, *, connection_down: bool, process_down: bool = False,
                      restored_after_view: bool = False) -> int:
    """How many subtasks the lead failed after its worker exited, with its connection down or up meanwhile.

    ``process_down``: the lead's process stopped while the worker exited, and a new lead starts.
    ``restored_after_view``: that new lead restores its saved subtask only after its process read
    the team's view, as a real one does (its view is read within milliseconds of attaching, its
    saved work later in ``UniversalAgent._connect_nats``).
    """

    layout = InstanceLayout.at(tmp_path / "instance")
    lead_profile = lead_host_profile(TEAM, ("TeamArchitect", "Researcher"), 2)
    worker_profile = startup_agent_host_profile(TEAM, WORKER_RUNTIME, "Researcher")
    stop = asyncio.Event()
    host, port = broker_url.removeprefix("nats://").split(":")
    proxy = _Proxy(host, int(port))
    proxy_url = await proxy.start()
    async with AsyncExitStack() as stack:
        await installation(stack, broker_url, layout, team_services_profile(TEAM), lead_profile, worker_profile)
        services_host = MessageHost(layout, team_services_profile(TEAM),
                                    await connect(stack, broker_url, TEAM_SERVICES_RUNTIME))
        serving = asyncio.create_task(serve_team(services_host, TEAM, stop, credentials_enforced=False))
        lead_host = AgentProcessHost(layout, lead_profile, TEAM, handlers=dict(LIVE_CONTROL_HANDLERS))
        worker_host = AgentProcessHost(layout, worker_profile, TEAM, handlers=dict(LIVE_CONTROL_HANDLERS))
        lead_connection = await nats.connect(proxy_url, inbox_prefix=f"_INBOX.{LEAD_HOST_RUNTIME}".encode(),
                                             allow_reconnect=True, reconnect_time_wait=0.5, max_reconnect_attempts=-1)
        stack.push_async_callback(lead_connection.close)
        worker_connection = await connect(stack, broker_url, WORKER_RUNTIME)
        try:
            lead_host.ensure_started(lead_connection)
            worker_host.ensure_started(worker_connection)
            await lead_host.wait_for_usable_partition(timeout=15)
            await worker_host.wait_for_usable_partition(timeout=15)
            lead_id = lead_host.draw_agent_id(prefix="lead")
            worker_id = worker_host.draw_agent_id(prefix="worker")
            # Asked of Researcher-1 by name: sent to its own mailbox, and no worker took it (no record).
            subtask = SimpleNamespace(task=SimpleNamespace(task_id="sub_1"),
                                      header=SimpleNamespace(to_routing_path=worker_id),
                                      meta=SimpleNamespace(to_agent_name="Researcher-1"))
            lead = stand_in(lead_id, "TeamLead", "TeamArchitect", is_lead=True, pending=[subtask])
            worker = stand_in(worker_id, "Researcher-1", "Researcher", is_lead=False)
            lead_host.attach(lead, agent_type="TeamArchitect", definition=DEFINITION, nc=lead_connection,
                             state=("idle", True))
            worker_host.attach(worker, agent_type="Researcher", definition=DEFINITION,
                               nc=worker_connection, state=("idle", True))
            await _until(lambda: worker_id in lead.known_agents.agent_map, timeout=30)
            if process_down:
                await lead_host.stop()
            if connection_down:
                proxy.cut()
                await asyncio.sleep(0.2)
            await asyncio.wrap_future(worker_host.detach(worker_id))  # exiting, session closed, record removed
            if process_down:
                # A fresh host and requester have no in-memory history of the worker.
                # Pending subtasks are the work recovered by the restarted lead, which then
                # checks them as UniversalAgent._connect_nats does.
                lead_host = AgentProcessHost(layout, lead_profile, TEAM, handlers=dict(LIVE_CONTROL_HANDLERS))
                agent_requests.configure_process_host(lead_host)
                restarted_nc = await connect(stack, broker_url, LEAD_HOST_RUNTIME)
                lead_host.ensure_started(restarted_nc)
                await lead_host.wait_for_usable_partition(timeout=15)
                lead2_id = lead_host.draw_agent_id(prefix="lead")
                lead = stand_in(lead2_id, "TeamLead", "TeamArchitect", is_lead=True,
                                pending=[] if restored_after_view else [subtask])
                lead_host.attach(lead, agent_type="TeamArchitect", definition=DEFINITION,
                                 nc=restarted_nc, state=("idle", True))
                if restored_after_view:
                    await _until(lambda: lead_host.team_agents is not None and lead_host.team_agents.ready.is_set(),
                                 timeout=30)
                    await asyncio.sleep(0.3)  # the view's first reading is over; nothing was told then
                    lead.task_manager.get_pending_subtasks = lambda: [subtask]
                report_restored_work(lead)
            if connection_down:
                await asyncio.sleep(2.0)
                proxy.refusing = False
            await _until(lambda: worker_id not in lead.known_agents.agent_map, timeout=60)
            await _until(lambda: lead.fail_subtask_spy.await_count > 0, timeout=30)
            await asyncio.sleep(1.0)  # nothing more arrives
            return lead.fail_subtask_spy.await_count
        finally:
            # Stopped also when a check above fails, so the test ends rather than hangs.
            agent_requests.configure_process_host(None)
            await lead_host.stop()
            await worker_host.stop()
            stop.set()
            await asyncio.gather(serving, return_exceptions=True)
            proxy.server.close()


@pytest.fixture(autouse=True)
def _route_fail_subtask_to_spy(monkeypatch: pytest.MonkeyPatch) -> None:
    from custom_agents import subtask_watchdog_runtime

    real_fail = subtask_watchdog_runtime._fail_subtask_and_reconcile_parent

    async def _dispatch(agent, **kwargs):
        spy = getattr(agent, "fail_subtask_spy", None)
        if spy is not None:
            return await spy(**kwargs)
        return await real_fail(agent, **kwargs)

    monkeypatch.setattr(subtask_watchdog_runtime, "_fail_subtask_and_reconcile_parent", _dispatch)


@pytest.mark.asyncio
@pytest.mark.parametrize(("connection_down", "process_down", "restored_after_view"), [
    (False, False, False), (True, False, False), (False, True, False),
    # F2, A2: the restarted lead restores its by-name subtask after its view was read.
    (False, True, True),
])
async def test_the_lead_fails_what_a_worker_left_untaken_also_when_it_missed_the_exit(
    broker: str, tmp_path: Path, connection_down: bool, process_down: bool,  # noqa: F811 - shared fixture
    restored_after_view: bool,
) -> None:
    assert await _exit_while(broker, tmp_path, connection_down=connection_down, process_down=process_down,
                             restored_after_view=restored_after_view) == 1


@pytest.mark.asyncio
async def test_the_lead_withdraws_and_fails_only_what_nobody_took_from_a_departed_workers_mailbox(
    broker: str, tmp_path: Path, caplog,  # noqa: F811 - shared fixture
) -> None:
    """F5 / Step 7b C19: with real team_services custody and protocol 1 work streams.

    The lead asked Researcher-1 for two tasks by name. The worker claimed the first in
    team_services custody (even if the lead's local delegated record still shows queued);
    the second remains unclaimed in team_services custody and in the worker's partition
    work stream. When the worker leaves, the lead checks team_services_task_custody,
    sends signed protocol 1 task.stop to work.team to withdraw and fail only the untaken
    subtask, and keeps the taken subtask for custody recovery and the watchdog.
    """

    import logging

    from custom_agents.protocol1_work import create_agent_protocol1_work_bridge
    from custom_transport.protocol1.live import utc_now
    from protocol1_durable.durable_outbox import (
        Protocol1DurableOutbox,
        jetstream_for_host,
    )
    from storage.config import resolve_storage_settings
    from storage.delegated_task_repository import DelegatedTaskRepository
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus
    from storage.team_custody_fsm import STATE_CLAIMED, STATE_WITHDRAWN
    from storage.team_custody_repository import TeamCustodyRepository
    from team_services.custody import TeamCustodyService
    from team_services.stream_withdrawal import StreamWithdrawalService
    from team_services.team_view import TeamViewTaskWriter
    from team_services.work_inbox import TeamWorkInbox

    layout = InstanceLayout.at(tmp_path / "instance")
    lead_profile = lead_host_profile(TEAM, ("TeamArchitect", "Researcher"), 2)
    worker_profile = startup_agent_host_profile(TEAM, WORKER_RUNTIME, "Researcher")
    stop = asyncio.Event()
    storage_settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "team.db")}}
    )
    records = DelegatedTaskRepository(storage_settings)
    custody_repo = TeamCustodyRepository(storage_settings)
    ts_outbox_repo = Protocol1DurableOutboxRepository(storage_settings)
    ts_replay = Protocol1ReplayLedger(storage_settings, receiver_scope=f"team~{TEAM}")

    async with AsyncExitStack() as stack:
        await installation(stack, broker, layout, team_services_profile(TEAM), lead_profile, worker_profile)
        services_host = MessageHost(layout, team_services_profile(TEAM), await connect(stack, broker, TEAM_SERVICES_RUNTIME))
        ts_logger = logging.getLogger("test_live_agent_exits.ts")
        ts_outbox = Protocol1DurableOutbox(
            ts_outbox_repo,
            lambda: None if services_host.live is None else jetstream_for_host(services_host.live),
            owner_scope=f"team_services:{TEAM}",
            identity_provider=lambda: services_host.live.identity,  # type: ignore[union-attr]
            clock=utc_now,
            logger=ts_logger,
        )
        team_view = TeamViewTaskWriter(
            team_id=TEAM,
            records_fn=lambda: services_host.records,
            repository=custody_repo,
            clock=utc_now,
            logger=ts_logger,
        )
        stream_withdrawal = StreamWithdrawalService(
            team_id=TEAM,
            nc_fn=lambda: None if services_host.live is None else services_host.live.nc,
            logger=ts_logger,
        )
        custody_service = TeamCustodyService(
            team_id=TEAM,
            repository=custody_repo,
            team_view=team_view,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: services_host.live.identity.installation if services_host.live is not None else None,
            stream_withdrawal=stream_withdrawal,
            clock=utc_now,
            logger=ts_logger,
        )
        work_inbox = TeamWorkInbox(
            team_id=TEAM,
            live_fn=lambda: services_host.live,
            conversations=None,
            outbox_repository=ts_outbox_repo,
            replay_ledger=ts_replay,
            custody=custody_service,
            outbox=ts_outbox,
            refresh_trust_fn=services_host.refresh_trust,
            owner_scope=f"team_services:{TEAM}",
            clock=utc_now,
            logger=ts_logger,
        )
        serving = asyncio.create_task(serve_team(services_host, TEAM, stop, families=(work_inbox.family(),), credentials_enforced=False))

        lead_host = AgentProcessHost(layout, lead_profile, TEAM, handlers=dict(LIVE_CONTROL_HANDLERS))
        worker_host = AgentProcessHost(layout, worker_profile, TEAM, handlers=dict(LIVE_CONTROL_HANDLERS))
        try:
            lead_nc = await connect(stack, broker, LEAD_HOST_RUNTIME)
            worker_nc = await connect(stack, broker, WORKER_RUNTIME)
            lead_host.ensure_started(lead_nc)
            worker_host.ensure_started(worker_nc)
            await lead_host.wait_for_usable_partition(timeout=15)
            await worker_host.wait_for_usable_partition(timeout=15)
            lead_id = lead_host.draw_agent_id(prefix="lead")
            worker_id = worker_host.draw_agent_id(prefix="worker")

            def by_name(task_id: str) -> SimpleNamespace:
                return SimpleNamespace(task=SimpleNamespace(task_id=task_id),
                                       header=SimpleNamespace(to_routing_path=worker_id),
                                       meta=SimpleNamespace(to_agent_name="Researcher-1"))

            lead = stand_in(lead_id, "TeamLead", "TeamArchitect", is_lead=True,
                            pending=[by_name("sub_taken"), by_name("sub_untaken")])
            lead._delegated_task_repository = records
            lead.stores.team_custody_repository = custody_repo
            worker = stand_in(worker_id, "Researcher-1", "Researcher", is_lead=False)
            lead_host.attach(lead, agent_type="TeamArchitect", definition=DEFINITION, nc=lead_nc, state=("idle", True))
            worker_host.attach(worker, agent_type="Researcher", definition=DEFINITION, nc=worker_nc, state=("idle", True))
            await _until(lambda: worker_id in lead.known_agents.agent_map, timeout=30)
            # The lead may see the worker before its own session is open. What it sends then waits
            # for the outbox drainer, which a real host runs and this test leaves out.
            await _until(
                lambda: lead_host.host.live.identity.can_sign_at(team=TEAM, agent=lead_id, moment=utc_now()),
                timeout=30,
            )

            lead_bridge = create_agent_protocol1_work_bridge(
                team_id=TEAM,
                agent_id=lead_id,
                agent_role="lead",
                outbox_repository=Protocol1DurableOutboxRepository(storage_settings),
                replay_ledger=Protocol1ReplayLedger(storage_settings, receiver_scope=f"agent:{TEAM}:{lead_id}"),
                js=lambda: jetstream_for_host(lead_host.host.live),
                owner_scope=f"host:{TEAM}:{LEAD_HOST_RUNTIME}",
                identity_provider=lambda: lead_host.host.live.identity,
                on_task_request=lambda *_args, **_kw: asyncio.sleep(0, result=ReplayStatus.NEW),
                team_custody_repo=custody_repo,
                owns_outbox_drainer=False,
            )
            worker_bridge = create_agent_protocol1_work_bridge(
                team_id=TEAM,
                agent_id=worker_id,
                agent_role="worker",
                outbox_repository=Protocol1DurableOutboxRepository(storage_settings),
                replay_ledger=Protocol1ReplayLedger(storage_settings, receiver_scope=f"agent:{TEAM}:{worker_id}"),
                js=lambda: jetstream_for_host(worker_host.host.live),
                owner_scope=f"host:{TEAM}:{WORKER_RUNTIME}",
                identity_provider=lambda: worker_host.host.live.identity,
                on_task_request=lambda *_args, **_kw: asyncio.sleep(0, result=ReplayStatus.NEW),
                team_custody_repo=custody_repo,
                team_lead_id_provider=lambda: lead_id,
                owns_outbox_drainer=False,
            )
            lead.protocol1.work_bridge = lead_bridge

            async def delegate(task_id: str) -> None:
                sent = await lead_bridge._outbox.enqueue_and_publish(
                    kind="task.request",
                    team=TEAM,
                    body={
                        "task_id": task_id,
                        "target": {"kind": "agent", "id": worker_id},
                        "work": {
                            "origin": "delegation",
                            "root_task_id": "root",
                            "parent_task_id": "root",
                            "reply_to": {"target": "agent", "id": lead_id},
                            "topology": "hub_and_spoke",
                        },
                        "instructions": f"part {task_id}",
                    },
                    audience={
                        "installation": lead_host.host.identity.installation,
                        "team": TEAM,
                        "target": "agent",
                        "id": worker_id,
                    },
                    agent=lead_id,
                )
                assert sent.published, sent.reason
                records.record_published(team_id=TEAM, task_id=task_id, parent_task_id="root", root_task_id="root",
                                         requester_agent_id=lead_id, named_agent_type="Researcher",
                                         target_agent_name="Researcher-1", publish_sequence=None)

            await delegate("sub_taken")
            await _until(lambda: custody_repo.get(TEAM, "sub_taken") is not None, timeout=15)
            await worker_bridge.send_task_claimed(
                task_id="sub_taken", reply_target="agent", reply_id=lead_id, parent_task_id="root"
            )
            await _until(
                lambda: (row := custody_repo.get(TEAM, "sub_taken")) is not None and row.state == STATE_CLAIMED,
                timeout=15,
            )
            await delegate("sub_untaken")
            await _until(lambda: custody_repo.get(TEAM, "sub_untaken") is not None, timeout=15)

            with caplog.at_level(logging.INFO):
                await asyncio.wrap_future(worker_host.detach(worker_id))
                await _until(lambda: lead.fail_subtask_spy.await_count > 0, timeout=30)
                await _until(
                    lambda: (row := custody_repo.get(TEAM, "sub_untaken")) is not None and row.state == STATE_WITHDRAWN,
                    timeout=15,
                )
                await asyncio.sleep(1.0)  # nothing more arrives

            [failed] = lead.fail_subtask_spy.await_args_list
            assert failed.kwargs["subtask_info"].task.task_id == "sub_untaken"
            assert "event=team_agent_left_subtask_kept" in caplog.text
            assert "subtask_id=sub_taken" in caplog.text
            taken_row = custody_repo.get(TEAM, "sub_taken")
            assert taken_row is not None and taken_row.state == STATE_CLAIMED
            untaken_row = custody_repo.get(TEAM, "sub_untaken")
            assert untaken_row is not None and untaken_row.state == STATE_WITHDRAWN
        finally:
            # Stopped also when a check above fails, so the test ends rather than hangs.
            await lead_host.stop()
            await worker_host.stop()
            stop.set()
            await asyncio.gather(serving, return_exceptions=True)
