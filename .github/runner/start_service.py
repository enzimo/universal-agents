"""Start an owned test service on an explicit, restart-stable loopback port."""

import argparse
import logging
import os
import socket
import subprocess
from pathlib import Path

LABEL = "com.universalagents.ci.job"
LOG = logging.getLogger("ua.ci.service")
# Where a NATS configuration file is mounted in the container; beside, not over, the image's own.
NATS_CONFIG_IN_CONTAINER = "/etc/ua-nats/server.conf"


def docker(*args):
    return subprocess.run(
        ["rtk", "proxy", "docker", *args], text=True, capture_output=True, timeout=180
    )


def nats_image_args(config):
    """The NATS container's image and arguments, with ``config`` mounted read-only when given.

    The live tests need the server to apply the partition mappings
    (scripts/write_nats_mapping_config.py writes them).
    """
    # The server's store is in memory (/tmp/nats): it is thrown away with the job. The
    # size is not memory in use. NATS refuses streams whose reserved space does not
    # fit on its disk, and 1 GB made seven tests fail that way.
    memory = ["--tmpfs", "/tmp:size=8g"]
    if config is None:
        return [*memory, "nats:2.15.3-alpine", "--jetstream"]
    return [
        *memory,
        "--volume",
        f"{Path(config).resolve()}:{NATS_CONFIG_IN_CONTAINER}:ro",
        "nats:2.15.3-alpine",
        "-c",
        NATS_CONFIG_IN_CONTAINER,
        "--jetstream",
    ]


def postgres_image_args(ssl_dir=None):
    """Build the PostgreSQL container args, optionally enabling TLS via a read-only SSL mount."""
    args = []
    if ssl_dir is not None:
        resolved = Path(ssl_dir).resolve()
        init_script = resolved / "00-enable-ssl.sh"
        args.extend(
            [
                "--volume",
                f"{resolved}:/etc/ua-pg-ssl:ro",
                "--volume",
                f"{init_script}:/docker-entrypoint-initdb.d/00-enable-ssl.sh:ro",
            ]
        )
    args.extend(
        [
            # In memory: the data is thrown away with the job, and writing it to
            # the runners' hard drive made the PostgreSQL tests four times slower.
            "--tmpfs",
            "/var/lib/postgresql:size=2g",
            "--env",
            "POSTGRES_DB=ua_live_tests",
            "--env",
            "POSTGRES_PASSWORD=postgres",
            "--env",
            "POSTGRES_USER=postgres",
            "postgres:18-alpine",
            # Throwaway CI database: disable crash-durability flushes and raise
            # max_connections so parallel pytest workers never starve for slots.
            "-c",
            "fsync=off",
            "-c",
            "synchronous_commit=off",
            "-c",
            "full_page_writes=off",
            "-c",
            "autovacuum=off",
            "-c",
            "checkpoint_timeout=30min",
            "-c",
            "max_connections=300",
        ]
    )
    return args


def start(service, config=None, ssl_dir=None):
    job_id = os.environ["UA_CI_ID"]
    name = os.environ[
        "NATS_DOCKER_CONTAINER" if service == "nats" else "UA_CI_POSTGRES"
    ]
    container_port = 4222 if service == "nats" else 5432
    image_args = (
        nats_image_args(config)
        if service == "nats"
        else postgres_image_args(ssl_dir)
    )
    (Path(os.environ["UA_CI_CACHE"]) / "docker-used").touch()
    for attempt in range(5):
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        # Docker-assigned ephemeral ports change on restart. An explicit port
        # is persisted in HostConfig. Retry only a race with another binder.
        result = docker(
            "run",
            "--detach",
            "--name",
            name,
            "--label",
            f"{LABEL}={job_id}",
            "--publish",
            f"127.0.0.1:{port}:{container_port}",
            *image_args,
        )
        if result.returncode == 0:
            break
        if not any(
            message in result.stderr.lower()
            for message in (
                "address already in use",
                "port is already allocated",
            )
        ):
            raise RuntimeError(result.stderr)
        owner = docker(
            "inspect", "--format", '{{index .Config.Labels "' + LABEL + '"}}', name
        )
        if owner.returncode or owner.stdout.strip() != job_id:
            raise RuntimeError(
                "Port allocation failed without a verifiably owned container"
            )
        removed = docker("rm", "--force", "--volumes", name)
        if removed.returncode:
            raise RuntimeError(removed.stderr)
        LOG.warning(
            "Port %s was claimed before Docker bound it; retry %s", port, attempt + 1
        )
    else:
        raise RuntimeError(
            "Unable to allocate a loopback service port after five attempts"
        )
    if service == "nats":
        endpoint = f"nats://127.0.0.1:{port}"
        values = {"NATS_URL": endpoint, "NATS_SERVERS": endpoint}
    else:
        dsn = f"postgresql://postgres:postgres@127.0.0.1:{port}/ua_live_tests"
        values = {"POSTGRES_DSN": dsn, "LIVE_TEST_POSTGRES_DSN": dsn}
    with Path(os.environ["GITHUB_ENV"]).open("a") as stream:
        stream.writelines(f"{key}={value}\n" for key, value in values.items())
    LOG.info("Started %s on loopback port %s", name, port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=("nats", "postgres"))
    parser.add_argument("--config", help="A NATS server configuration file to start with (nats only).")
    parser.add_argument("--ssl-dir", help="Directory containing server.crt, server.key, and 00-enable-ssl.sh (postgres only).")
    args = parser.parse_args()
    if args.config and args.service != "nats":
        parser.error("--config is for the nats service")
    if args.ssl_dir and args.service != "postgres":
        parser.error("--ssl-dir is for the postgres service")
    logging.basicConfig(level=logging.INFO)
    start(args.service, args.config, args.ssl_dir)
