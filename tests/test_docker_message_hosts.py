"""The launcher's preparation of the message hosts' keys, and how it starts the installation authority
and the team services.

docker.message_hosts; the live runs of the real processes are in
tests/test_live_installation_authority.py and tests/test_live_launcher_message_services.py.
"""

from __future__ import annotations

import json
import logging
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from custom_transport.protocol1.bootstrap import read_bundle, write_bundle
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from custom_transport.protocol1.host_keys import HOST_KEYS_FILENAME, load_authority_keys, load_host_keys
from docker import message_hosts
from installation_authority.expected_hosts import ExpectedHost, read_expected_hosts
from installation_authority.service import AUTHORITY_RUNTIME
from ua_kernel.instance_layout import InstanceLayout
from runtime_settings.transport import QueueSettings, TransportSettings
from team_services import serving


def test_the_first_start_makes_the_keys_the_bundle_and_the_list(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path)
    installation = message_hosts.prepare_message_host_trust(layout, partitions=96)
    assert installation.startswith("ua-")
    authority = load_authority_keys(layout)
    assert authority.installation == installation
    assert load_host_keys(layout, AUTHORITY_RUNTIME).runtime == AUTHORITY_RUNTIME
    bundle = read_bundle(layout.trust_bootstrap_path)
    assert (bundle.installation, bundle.authority_keys) == (installation, ((authority.key_id, authority.public_key_text),))
    assert bundle.partitions == 96
    assert read_expected_hosts(layout.trust_expected_hosts_path) == {}
    assert stat.S_IMODE(layout.trust_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((layout.host_trust_dir(AUTHORITY_RUNTIME) / HOST_KEYS_FILENAME).stat().st_mode) == 0o600
    # The key the gateway and the team services share for people's delivery references.
    assert stat.S_IMODE(layout.trust_delivery_ref_key_path.stat().st_mode) == 0o600


def test_later_starts_keep_the_installation_its_keys_and_the_authoritys_records(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path)
    installation = message_hosts.prepare_message_host_trust(layout, partitions=96)
    key_id = load_authority_keys(layout).key_id
    delivery_ref = DeliveryRefs.load(layout, "team_one").ref("session_one")
    record = {"record": "revocations", "sequence": 7}
    write_bundle(layout.trust_bootstrap_path, read_bundle(layout.trust_bootstrap_path).with_records([record]))
    host = ExpectedHost("team-services", "team-services.0123", "AAAA", frozenset({"team_services"}), frozenset({"team_one"}))
    assert message_hosts.prepare_message_host_trust(layout, {"team-services": host}, partitions=96) == installation
    assert load_authority_keys(layout).key_id == key_id
    # A chat keeps its reference across starts, so schedules stay listed for it.
    assert DeliveryRefs.load(layout, "team_one").ref("session_one") == delivery_ref
    assert read_bundle(layout.trust_bootstrap_path).records == (record,)
    assert set(read_expected_hosts(layout.trust_expected_hosts_path)) == {"team-services"}
    # A host the launcher no longer starts loses automatic approval at the next start.
    message_hosts.prepare_message_host_trust(layout, partitions=96)
    assert read_expected_hosts(layout.trust_expected_hosts_path) == {}


def test_a_changed_partition_count_is_written_and_logged(tmp_path: Path, caplog) -> None:
    """The authority, not the launcher, refuses a count the team's streams were not made with."""

    layout = InstanceLayout.at(tmp_path)
    message_hosts.prepare_message_host_trust(layout, partitions=96)
    record = {"record": "revocations", "sequence": 7}
    write_bundle(layout.trust_bootstrap_path, read_bundle(layout.trust_bootstrap_path).with_records([record]))

    message_hosts.prepare_message_host_trust(layout, partitions=64)

    assert (read_bundle(layout.trust_bootstrap_path).partitions, read_bundle(layout.trust_bootstrap_path).records) == (
        64, (record,))
    assert "event=partition_count_changed setting=transport.queues.partitions previous=96 count=64" in caplog.text
    assert "the installation authority refuses to start when the teams' message streams were made with another" \
           in caplog.text


def test_a_lost_bundle_is_rebuilt_for_the_same_installation(tmp_path: Path, caplog) -> None:
    layout = InstanceLayout.at(tmp_path)
    installation = message_hosts.prepare_message_host_trust(layout, partitions=96)
    layout.trust_bootstrap_path.unlink()
    assert message_hosts.prepare_message_host_trust(layout, partitions=96) == installation
    assert read_bundle(layout.trust_bootstrap_path).installation == installation
    assert "event=bootstrap_bundle_rewritten" not in caplog.text


def test_a_bundle_that_does_not_read_is_rebuilt_with_a_warning(tmp_path: Path, caplog) -> None:
    """A bundle without a partition count, for example: the authority signs its records again."""

    layout = InstanceLayout.at(tmp_path)
    installation = message_hosts.prepare_message_host_trust(layout, partitions=96)
    write_bundle(layout.trust_bootstrap_path,
                 read_bundle(layout.trust_bootstrap_path).with_records([{"record": "revocations", "sequence": 7}]))
    document = json.loads(layout.trust_bootstrap_path.read_text())
    del document["partitions"]
    layout.trust_bootstrap_path.write_text(json.dumps(document))

    assert message_hosts.prepare_message_host_trust(layout, partitions=96) == installation

    bundle = read_bundle(layout.trust_bootstrap_path)
    assert (bundle.installation, bundle.partitions, bundle.records) == (installation, 96, ())
    assert "event=bootstrap_bundle_rewritten reason=The bootstrap bundle" in caplog.text
    assert "holds no partition count" in caplog.text


def ready_bundle_writer(layout: InstanceLayout, sequence: int) -> list[str]:
    """A stand-in authority that writes a certificate and a newer revocations record, then waits."""

    script = (
        "import json, sys, time\n"
        f"path = {str(layout.trust_bootstrap_path)!r}\n"
        "bundle = json.load(open(path))\n"
        f"bundle['records'] = [{{'record': 'certificate', 'body': {{'runtime': '{AUTHORITY_RUNTIME}'}}}}, "
        f"{{'record': 'revocations', 'sequence': {sequence}}}]\n"
        "json.dump(bundle, open(path, 'w'))\n"
        "time.sleep(30)\n"
    )
    return [sys.executable, "-c", script]


def test_the_launcher_waits_until_the_authority_signed_its_records(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path)
    message_hosts.prepare_message_host_trust(layout, partitions=96)
    process = message_hosts.start_installation_authority(layout, ready_bundle_writer(layout, 5), {}, cwd=tmp_path,
                                                         timeout_seconds=10)
    try:
        assert process.poll() is None
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_an_authority_that_exits_or_stays_silent_stops_the_launch(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path)
    message_hosts.prepare_message_host_trust(layout, partitions=96)
    with pytest.raises(RuntimeError, match="exited with code 3"):
        message_hosts.start_installation_authority(layout, [sys.executable, "-c", "raise SystemExit(3)"], {},
                                                   cwd=tmp_path, timeout_seconds=10)
    with pytest.raises(RuntimeError, match="did not get ready within"):
        message_hosts.start_installation_authority(layout, [sys.executable, "-c", "import time; time.sleep(30)"], {},
                                                   cwd=tmp_path, timeout_seconds=0.5)
    # A record from an earlier start does not count as ready: the revocations must be signed now.
    write_bundle(layout.trust_bootstrap_path, read_bundle(layout.trust_bootstrap_path).with_records(
        [{"record": "certificate", "body": {"runtime": AUTHORITY_RUNTIME}}, {"record": "revocations", "sequence": 9}]))
    with pytest.raises(RuntimeError, match="did not get ready within"):
        message_hosts.start_installation_authority(layout, ready_bundle_writer(layout, 9), {}, cwd=tmp_path,
                                                   timeout_seconds=1)
    assert json.loads(layout.trust_bootstrap_path.read_text())["records"][1]["sequence"] == 9


# --- the team services: the launcher waits until they serve ---------------------------------


def team_services_stand_in(layout: InstanceLayout, *, serve_after: float | None, pid_offset: int = 0,
                           exit_code: int | None = None) -> list[str]:
    """A stand-in for the team services: after ``serve_after`` seconds it says it serves, as
    team_services.serving does, naming its process (or another one with ``pid_offset``), then waits."""

    script = "import json, os, sys, time\n"
    if exit_code is not None:
        script += f"sys.exit({exit_code})\n"
    if serve_after is not None:
        script += (f"time.sleep({serve_after})\n"
                   f"path = {str(layout.team_services_serving_path)!r}\n"
                   "os.makedirs(os.path.dirname(path), exist_ok=True)\n"
                   f"json.dump({{'pid': os.getpid() + {pid_offset}, 'instance': 'stand-in'}}, open(path + '.new', 'w'))\n"
                   "os.replace(path + '.new', path)\n")
    script += "time.sleep(30)\n"
    return [sys.executable, "-c", script]


def stop(process: subprocess.Popen[bytes]) -> None:
    process.terminate()
    process.wait(timeout=5)


def test_the_launcher_waits_until_the_team_services_serve(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path)
    started = time.monotonic()
    process = message_hosts.start_team_services(layout, team_services_stand_in(layout, serve_after=0.5), {},
                                                cwd=tmp_path, timeout_seconds=10)
    try:
        assert time.monotonic() - started >= 0.5, "it returned before they served"
        assert process.poll() is None
        assert serving.serving_process(layout) == process.pid
    finally:
        stop(process)


def test_while_another_instances_lease_holds_the_team_services_back_the_launcher_keeps_waiting_and_says_so(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """After an unclean stop the stopped instance's lease holds the new one back (about 40 seconds, here 2)."""

    layout = InstanceLayout.at(tmp_path)
    monkeypatch.setattr(message_hosts, "WAIT_REPORT_SECONDS", 0.5)
    started = time.monotonic()
    with caplog.at_level(logging.INFO, logger="docker.message_hosts"):
        process = message_hosts.start_team_services(layout, team_services_stand_in(layout, serve_after=2), {},
                                                    cwd=tmp_path, timeout_seconds=10)
    try:
        assert time.monotonic() - started >= 2
        assert serving.serving_process(layout) == process.pid
        waits = [record.getMessage() for record in caplog.records if "event=message_service_waiting" in record.getMessage()]
        assert waits and all("Still waiting for the team services" in wait and "lease" in wait for wait in waits)
        assert "event=team_services_started" in caplog.text
    finally:
        stop(process)


def test_the_bounded_wait_covers_a_stopped_instances_lease() -> None:
    from custom_messages.wire.kinds import CLOCK_SKEW_SECONDS
    from team_services.lock import LEASE

    assert message_hosts.team_services_ready_timeout(1) > LEASE.total_seconds() + CLOCK_SKEW_SECONDS + 30


def test_the_wait_for_the_authority_grows_with_the_copies_of_each_stream() -> None:
    """A team's first start took 1.8 s with one copy and 20.7 s with three (nats-server 2.15.1): a margin of 15 for both."""

    assert message_hosts.authority_ready_timeout(1) - message_hosts.AUTHORITY_START_SECONDS >= 15 * 1.8
    for replicas in (3, 5):
        assert message_hosts.authority_ready_timeout(replicas) - message_hosts.AUTHORITY_START_SECONDS >= 14 * 20.7
        assert message_hosts.team_services_ready_timeout(replicas) > message_hosts.authority_ready_timeout(replicas)


def test_a_serving_file_of_an_earlier_or_another_process_does_not_count(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path)
    # An earlier run's file, even one naming a process id the new process may get again after a restart.
    layout.team_services_serving_path.parent.mkdir(parents=True)
    layout.team_services_serving_path.write_text(json.dumps({"pid": os.getpid(), "instance": "earlier"}))
    with pytest.raises(RuntimeError, match="team services did not get ready within 1 seconds: .*lease"):
        message_hosts.start_team_services(layout, team_services_stand_in(layout, serve_after=None), {}, cwd=tmp_path,
                                          timeout_seconds=1)
    assert not layout.team_services_serving_path.exists(), "the launcher removed the earlier file"
    with pytest.raises(RuntimeError, match="did not get ready within"):
        message_hosts.start_team_services(layout, team_services_stand_in(layout, serve_after=0, pid_offset=1), {},
                                          cwd=tmp_path, timeout_seconds=1)


def test_team_services_that_exit_before_serving_stop_the_launch(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path)
    with pytest.raises(RuntimeError, match="team services exited with code 4 before getting ready"):
        message_hosts.start_team_services(layout, team_services_stand_in(layout, serve_after=None, exit_code=4), {},
                                          cwd=tmp_path, timeout_seconds=10)


def test_a_stop_during_the_wait_returns_the_team_services_still_starting(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path)
    process = message_hosts.start_team_services(layout, team_services_stand_in(layout, serve_after=None), {},
                                                cwd=tmp_path, timeout_seconds=10, stop_requested=lambda: True)
    try:
        assert process.poll() is None
    finally:
        stop(process)


def test_team_services_whose_serving_file_cannot_be_read_are_stopped(tmp_path: Path, monkeypatch) -> None:
    """A wait that ends with an error, here a damaged serving file, must not leave the process running
    unrecorded, holding the team's lock where the launcher cannot stop it."""

    layout = InstanceLayout.at(tmp_path)
    started = _recording_popen(monkeypatch)
    script = ("import os, time\n"
              f"path = {str(layout.team_services_serving_path)!r}\n"
              "os.makedirs(os.path.dirname(path), exist_ok=True)\n"
              "open(path, 'w').write('{}')\n"
              "time.sleep(30)\n")
    with pytest.raises(ValueError, match="does not name a process"):
        message_hosts.start_team_services(layout, [sys.executable, "-c", script], {}, cwd=tmp_path, timeout_seconds=10)
    assert started[0].poll() is not None, "stopped"


def test_the_serving_file_names_the_process_and_a_damaged_one_is_an_error(tmp_path: Path) -> None:
    from datetime import datetime, timezone

    layout = InstanceLayout.at(tmp_path)
    assert serving.serving_process(layout) is None
    serving.mark_serving(layout, "instance-1", datetime(2026, 11, 6, tzinfo=timezone.utc))
    assert serving.serving_process(layout) == os.getpid()
    assert json.loads(layout.team_services_serving_path.read_text())["instance"] == "instance-1"
    serving.forget_serving(layout)
    assert serving.serving_process(layout) is None
    layout.team_services_serving_path.write_text("{}")
    with pytest.raises(ValueError, match="does not name a process"):
        serving.serving_process(layout)


# --- both, at launch and on a restart of everything ------------------------------------------


class FakeProcess:
    def __init__(self, name: str, events: list[str]):
        self.name, self.events, self.code = name, events, None
        self.pid = 1

    def poll(self):
        return self.code

    def terminate(self) -> None:
        self.events.append(f"stop:{self.name}")
        self.code = 0


def test_message_services_start_in_order_with_the_hosts_written_first_and_stop_in_reverse(
    tmp_path: Path, monkeypatch
) -> None:
    layout = InstanceLayout.at(tmp_path)
    events: list[str] = []
    limits = iter([2, 5])
    transports = iter([TransportSettings(), TransportSettings(replicas=3, queues=QueueSettings(partitions=7))])

    def hosts() -> dict[str, ExpectedHost]:
        limit = next(limits)
        events.append(f"hosts:{limit}")
        return {"lead-host": ExpectedHost("lead-host", "lead-host.0123", "AAAA", frozenset({"lead_host"}),
                                          frozenset({"team_one"}), frozenset({"researcher"}), limit)}

    def start(name: str):
        def started(layout_, command, env, *, cwd, timeout_seconds, stop_requested):
            listed = read_expected_hosts(layout_.trust_expected_hosts_path)["lead-host"].session_limit
            count = read_bundle(layout_.trust_bootstrap_path).partitions
            events.append(f"start:{name}:{env['ROLE']}:hosts={listed}:partitions={count}:wait={timeout_seconds:.0f}")
            return FakeProcess(name, events)
        return started

    monkeypatch.setattr(message_hosts, "start_installation_authority", start("authority"))
    monkeypatch.setattr(message_hosts, "start_team_services", start("team-services"))
    services = message_hosts.MessageServices(layout, hosts, lambda: next(transports), ["authority"],
                                             {"ROLE": "authority"}, ["team-services"], {"ROLE": "team-services"},
                                             cwd=tmp_path)
    one, three = (message_hosts.authority_ready_timeout(1), message_hosts.team_services_ready_timeout(1)), (
        message_hosts.authority_ready_timeout(3), message_hosts.team_services_ready_timeout(3))

    assert services.start() is True
    assert [name for name, _ in services.processes()] == ["installation authority", "team services"]
    services.stop(lambda process, _name: process.terminate())
    assert services.processes() == ()
    # Again, as a restart of everything does: the hosts and the transport settings are read and the
    # partition count written again first, the waits follow the saved replica count, and the
    # environments get their copies of saved settings recomputed.
    assert services.start(lambda env, process: {**env, "ROLE": f"{env['ROLE']}+{process}"}) is True
    assert events == [
        "hosts:2", f"start:authority:authority:hosts=2:partitions=96:wait={one[0]:.0f}",
        f"start:team-services:team-services:hosts=2:partitions=96:wait={one[1]:.0f}",
        "stop:team-services", "stop:authority",
        "hosts:5", f"start:authority:authority+installation authority:hosts=5:partitions=7:wait={three[0]:.0f}",
        f"start:team-services:team-services+team services:hosts=5:partitions=7:wait={three[1]:.0f}",
    ]


def test_a_stop_while_the_authority_starts_does_not_start_the_team_services(tmp_path: Path, monkeypatch) -> None:
    layout = InstanceLayout.at(tmp_path)
    events: list[str] = []
    monkeypatch.setattr(message_hosts, "start_installation_authority",
                        lambda *_args, **_kwargs: FakeProcess("authority", events))
    monkeypatch.setattr(message_hosts, "start_team_services", lambda *_args, **_kwargs: pytest.fail("not started"))
    services = message_hosts.MessageServices(layout, dict, TransportSettings, ["authority"], {}, ["team-services"], {},
                                             cwd=tmp_path)
    assert services.start(stop_requested=lambda: True) is False
    assert [name for name, _ in services.processes()] == ["installation authority"], "stopped with the others"


def test_a_lost_authority_key_starts_a_new_installation(tmp_path: Path, caplog) -> None:
    """A new key could check nothing the old one signed, so the bundle's id is not reused: every host joins anew."""

    layout = InstanceLayout.at(tmp_path)
    old = message_hosts.prepare_message_host_trust(layout, partitions=96)
    write_bundle(layout.trust_bootstrap_path, read_bundle(layout.trust_bootstrap_path).with_records(
        [{"record": "revocations", "sequence": 7}]))
    (layout.trust_authority_dir / "authority-key.json").unlink()
    new = message_hosts.prepare_message_host_trust(layout, partitions=96)
    assert new != old and new.startswith("ua-")
    assert load_authority_keys(layout).installation == new
    bundle = read_bundle(layout.trust_bootstrap_path)
    assert bundle.installation == new and bundle.records == ()
    assert "event=installation_authority_key_missing" in caplog.text


def _recording_popen(monkeypatch) -> list[subprocess.Popen[bytes]]:
    started: list[subprocess.Popen[bytes]] = []
    real = subprocess.Popen

    def popen(*args, **kwargs):
        process = real(*args, **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(message_hosts.subprocess, "Popen", popen)
    return started


def test_an_authority_that_is_not_ready_in_time_is_stopped(tmp_path: Path, monkeypatch) -> None:
    layout = InstanceLayout.at(tmp_path)
    message_hosts.prepare_message_host_trust(layout, partitions=96)
    started = _recording_popen(monkeypatch)
    with pytest.raises(RuntimeError, match="did not get ready within"):
        message_hosts.start_installation_authority(layout, [sys.executable, "-c", "import time; time.sleep(30)"], {},
                                                   cwd=tmp_path, timeout_seconds=0.5)
    assert started[0].poll() is not None


def test_an_interrupted_wait_stops_the_authority(tmp_path: Path, monkeypatch) -> None:
    layout = InstanceLayout.at(tmp_path)
    message_hosts.prepare_message_host_trust(layout, partitions=96)
    started = _recording_popen(monkeypatch)

    def interrupt(*_args) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(message_hosts, "_ready", interrupt)
    with pytest.raises(KeyboardInterrupt):
        message_hosts.start_installation_authority(layout, [sys.executable, "-c", "import time; time.sleep(30)"], {},
                                                   cwd=tmp_path, timeout_seconds=10)
    assert started[0].poll() is not None


def test_message_services_after_authority_ready_runs_between_authority_and_team_services(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C39: the authority-token conversion hook runs after installation-authority is ready and
    before team-services starts."""

    layout = InstanceLayout.at(tmp_path)
    events: list[str] = []

    def fake_start(name: str):
        def _start(*_args, **_kwargs):
            events.append(f"start:{name}")
            return FakeProcess(name, events)

        return _start

    monkeypatch.setattr(message_hosts, "start_installation_authority", fake_start("authority"))
    monkeypatch.setattr(message_hosts, "start_team_services", fake_start("team-services"))

    services = message_hosts.MessageServices(
        layout,
        dict,
        TransportSettings,
        ["authority"],
        {},
        ["team-services"],
        {},
        cwd=tmp_path,
        after_authority_ready=lambda: events.append("hook:after_authority_ready"),
    )

    assert services.start() is True
    assert events == ["start:authority", "hook:after_authority_ready", "start:team-services"]


def test_after_authority_ready_failure_stops_authority_and_returns_exit_code_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C39: if the conversion hook fails, team-services never starts, the authority and external
    processes are stopped cleanly, and launch stops with exit code 2."""

    from docker.launch_headless import start_message_services_before_services

    layout = InstanceLayout.at(tmp_path)
    events: list[str] = []
    ext_process = FakeProcess("nats", events)

    monkeypatch.setattr(
        message_hosts,
        "start_installation_authority",
        lambda *_args, **_kwargs: (events.append("start:authority"), FakeProcess("authority", events))[1],
    )
    monkeypatch.setattr(
        message_hosts,
        "start_team_services",
        lambda *_args, **_kwargs: pytest.fail("team-services must not start when after_authority_ready fails"),
    )
    monkeypatch.setattr(
        "docker.launch_headless.terminate_process",
        lambda process, _name: process.terminate(),
    )

    def failing_hook() -> None:
        events.append("hook:fail")
        raise RuntimeError("Authority-token first-start conversion exited with status 1")

    services = message_hosts.MessageServices(
        layout,
        dict,
        TransportSettings,
        ["authority"],
        {},
        ["team-services"],
        {},
        cwd=tmp_path,
        after_authority_ready=failing_hook,
    )

    with caplog.at_level(logging.ERROR, logger="docker.launch_headless"):
        code = start_message_services_before_services(
            services,
            external_processes=(("nats", ext_process),),  # type: ignore[arg-type]
            before_external_shutdown=lambda: events.append("before_external_shutdown"),
        )

    assert code == 2
    assert events == [
        "start:authority",
        "hook:fail",
        "stop:authority",
        "before_external_shutdown",
        "stop:nats",
    ]
    assert "Authority-token first-start conversion exited with status 1" in caplog.text


def test_message_host_stop_does_not_mask_startup_error_when_sigkill_wait_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Cleanup after a failed start must log rather than raise TimeoutExpired after SIGKILL so the startup error survives."""
    layout = InstanceLayout.at(tmp_path)
    events: list[str] = []

    class _UnkillableProc:
        pid = 88888

        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            events.append("terminate")

        def kill(self) -> None:
            events.append("kill")

        def wait(self, timeout: float | None = None) -> int:
            events.append(f"wait:{timeout}")
            raise subprocess.TimeoutExpired(cmd="stuck", timeout=timeout or 0)

    monkeypatch.setattr(message_hosts.subprocess, "Popen", lambda *_a, **_kw: _UnkillableProc())
    monkeypatch.setattr(message_hosts, "serving_process", lambda _layout: (_ for _ in ()).throw(RuntimeError("read failed")))

    with caplog.at_level(logging.ERROR, logger="docker.message_hosts"):
        with pytest.raises(RuntimeError, match="read failed"):
            message_hosts.start_team_services(layout, ["team-services"], {}, cwd=tmp_path, timeout_seconds=1.0)

    assert events == ["terminate", "wait:10.0", "kill", "wait:5.0"]
    assert "event=message_service_kill_failed" in caplog.text
    assert "pid=88888" in caplog.text
