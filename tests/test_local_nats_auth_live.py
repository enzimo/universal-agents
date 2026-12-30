"""Live check that the managed local NATS server requires authentication.

Agent-run code executes in a sandbox that cannot read runtime credentials, but
it can open network connections. The local message bus must therefore reject
connections that do not present the generated credentials.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from tests.live_nats_support import find_nats_server_binary
import socket
import urllib.request
from pathlib import Path

import nats
import pytest

import docker.nats_service as nats_service
from assistant_gateway.storage_capacity import StoreDisk, store_disk
from custom_transport.bundled_nats_monitor import bundled_running_room
from custom_transport.jetstream_account import BUNDLED_STORAGE_SHARE
from custom_transport.nats_adapter import NatsJwtCredentialSource
from custom_transport.protocol1.mapping_check import check_partition_mapping
from custom_transport.protocol1.nats_jwt import NatsSigningKey
from custom_transport.protocol1.nats_operator import (
    load_nats_account_signing_keys,
    sign_authority_user_jwt,
)
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.nats_service_config import BUNDLED_NATS_STORE_DIR_ENV
from tests.owned_processes import stopped_at_exit


_LISTENING = re.compile(r"Listening for client connections on 127\.0\.0\.1:(\d+)")


def _connect_reply(
    port: int,
    *,
    user_jwt: str,
    user_key: NatsSigningKey,
    padding: int,
) -> str:
    """Send one operator-mode CONNECT line carrying ``padding`` bytes (as a large credential would) and PING."""

    with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
        info_raw = b""
        while b"\r\n" not in info_raw:
            chunk = conn.recv(4096)
            if not chunk:
                break
            info_raw += chunk
        info_line = info_raw.split(b"\r\n", 1)[0].decode("utf-8")
        assert info_line.startswith("INFO "), info_line
        nonce = json.loads(info_line[5:])["nonce"]
        sig = NatsJwtCredentialSource(user_jwt, user_key).signature_cb(nonce.encode("utf-8")).decode("ascii")
        line = json.dumps(
            {
                "jwt": user_jwt,
                "sig": sig,
                "verbose": False,
                "pedantic": False,
                "name": "x" * padding,
            }
        )
        conn.sendall(f"CONNECT {line}\r\nPING\r\n".encode())
        reply = b""
        while b"\r\n" not in reply:
            chunk = conn.recv(4096)
            if not chunk:
                break
            reply += chunk
    return reply.decode(errors="replace")


@pytest.mark.skipif(find_nats_server_binary() is None, reason="nats-server binary is not installed")
def test_managed_nats_rejects_unauthenticated_clients(tmp_path: Path, monkeypatch) -> None:
    # The server picks both its ports itself: a port the test picked and closed first could be
    # taken by another test's server. The start waits until this server says it is ready, and
    # its startup log names the port it listens on.
    monkeypatch.setattr(nats_service, "INTERNAL_NATS_PORT", -1)
    monkeypatch.setattr(nats_service, "INTERNAL_NATS_MONITOR_PORT", -1)
    # Like the launcher, pass a full environment without NATS credentials.
    env = {key: value for key, value in os.environ.items() if not key.startswith("NATS_")}
    layout = InstanceLayout.at(tmp_path / "instance")
    process = nats_service.start_local_nats(
        env=env,
        logger=logging.getLogger("test_local_nats_auth_live"),
        cwd=tmp_path,
        partitions=7,
        layout=layout,
        service_root=tmp_path / "nats",
    )
    jetstream, control_line, _minimum = nats_service.contract_server_settings()
    store = tmp_path / "nats" / "data"
    with stopped_at_exit(process, name="nats-server of the managed start"):
        # The runtime's processes learn where the bundled server keeps its store (the Status page's room check).
        assert env[BUNDLED_NATS_STORE_DIR_ENV] == str(store)
        # Operator mode writes no shared login env vars or auth/credentials.json.
        assert "NATS_USER" not in env
        assert "NATS_PASSWORD" not in env
        assert not (tmp_path / "nats" / "auth" / "credentials.json").exists()
        cmdline = Path(f"/proc/{process.pid}/cmdline").read_bytes().decode()
        assert "SA" not in cmdline and "SO" not in cmdline and "SU" not in cmdline

        signing_keys = load_nats_account_signing_keys(layout)
        user_key = NatsSigningKey.generate("user")
        user_jwt, _ = sign_authority_user_jwt(
            signing_keys,
            user_public_key=user_key.public_key,
            installation="test-inst",
            teams=(),
            lifetime_seconds=300,
        )
        cred_source = NatsJwtCredentialSource(user_jwt, user_key)

        startup_log = (tmp_path / "nats" / "log" / "nats-server-startup.log").read_text()
        listening = _LISTENING.search(startup_log)
        assert listening is not None
        port = int(listening.group(1))
        monitoring = re.search(r"Starting http monitor on 127\.0\.0\.1:(\d+)", startup_log)
        assert monitoring is not None
        monitor_port = int(monitoring.group(1))
        url = f"nats://127.0.0.1:{port}"

        async def probe() -> None:
            with pytest.raises(Exception) as denied:
                await nats.connect(url, connect_timeout=2, max_reconnect_attempts=0, allow_reconnect=False)
            assert "authorization" in str(denied.value).lower()
            client = await nats.connect(
                url,
                user_jwt_cb=cred_source.user_jwt_cb,
                signature_cb=cred_source.signature_cb,
                connect_timeout=2,
                allow_reconnect=False,
            )
            # The partition mappings are in force at the saved count (contract README, "Partitions").
            await check_partition_mapping(client, sender="authority", count=7)
            await client.close()
            # The contract's server settings are in force (docker.nats_service.contract_server_settings).
            # Straight to the local server, whatever HTTP proxy the environment names.
            local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            varz = json.loads(local.open(f"http://127.0.0.1:{monitor_port}/varz", timeout=2).read())
            assert varz["max_control_line"] == control_line
            assert varz["jetstream"]["config"]["sync_always"] is (jetstream["sync_interval"] == "always")
            # The configuration's jetstream block keeps the store folder the command line names (-sd),
            # so an upgraded instance finds its queued work.
            assert varz["jetstream"]["config"]["store_dir"] == str(store / "jetstream")
            # With no max_file_store the server's room is three quarters of the free space on the store's
            # disk and of what its streams store, as the Status page measures them
            # (assistant_gateway.storage_capacity.store_disk), and the page reads the room it runs with
            # through bundled_running_room. Within 1%: other programs write to the disk between the
            # server's start and this measurement.
            disk = store_disk(store)
            assert isinstance(disk, StoreDisk)
            running = bundled_running_room(monitor_port)
            assert running.room == varz["jetstream"]["config"]["max_storage"]
            assert running.stored == varz["jetstream"]["stats"]["storage"]
            assert running.room == pytest.approx(BUNDLED_STORAGE_SHARE * (disk.free + running.stored), rel=0.01)

        asyncio.run(probe())
        # A connection line as long as the largest credential the contract allows, plus the rest
        # of a CONNECT line, is accepted; a longer one is refused.
        max_credential_bytes = control_line - nats_service.CONNECT_LINE_ROOM_BYTES
        padding_within_limit = max(0, max_credential_bytes - len(user_jwt))
        assert _connect_reply(
            port, user_jwt=user_jwt, user_key=user_key, padding=padding_within_limit
        ).startswith("PONG")
        assert "maximum control line exceeded" in _connect_reply(
            port, user_jwt=user_jwt, user_key=user_key, padding=control_line
        ).lower()
