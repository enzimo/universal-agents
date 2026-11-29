"""Start an owned test service on an explicit, restart-stable loopback port."""

import argparse
import logging
import os
import socket
import subprocess
from pathlib import Path

LABEL = "com.universalagents.ci.job"
LOG = logging.getLogger("ua.ci.service")


def docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["rtk", "proxy", "docker", *args], text=True, capture_output=True, timeout=180
    )


def verify_binary(binary: Path) -> str:
    result = subprocess.run(
        [str(binary), "--version"], text=True, capture_output=True, timeout=30
    )
    if result.returncode != 0:
        raise RuntimeError(
            result.stderr.strip()
            or f"{binary} --version exited with status {result.returncode}"
        )
    return result.stdout.strip()


def export_nats_server(container: str, cache_dir: Path) -> Path:
    """Copy the static nats-server binary from the owned container into job cache."""
    binary = cache_dir / "nats-server"
    copied = docker("cp", "-L", f"{container}:/usr/local/bin/nats-server", str(binary))
    if copied.returncode != 0:
        raise RuntimeError(
            copied.stderr.strip() or f"Failed to copy nats-server from {container}"
        )
    if not binary.is_file():
        raise RuntimeError(f"Copied nats-server binary missing at {binary}")
    binary.chmod(0o755)
    version = verify_binary(binary)
    LOG.info("Exported %s (%s)", binary, version)
    return binary


def start(service: str) -> None:
    job_id = os.environ["UA_CI_ID"]
    name = os.environ[
        "NATS_DOCKER_CONTAINER" if service == "nats" else "UA_CI_POSTGRES"
    ]
    container_port = 4222 if service == "nats" else 5432
    image_args = (
        ["nats:2.10-alpine", "--jetstream"]
        if service == "nats"
        else [
            "--env",
            "POSTGRES_DB=ua_live_tests",
            "--env",
            "POSTGRES_PASSWORD=postgres",
            "--env",
            "POSTGRES_USER=postgres",
            "postgres:16-alpine",
        ]
    )
    cache_dir = Path(os.environ["UA_CI_CACHE"])
    (cache_dir / "docker-used").touch()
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
        binary = export_nats_server(name, cache_dir)
        values = {
            "NATS_URL": endpoint,
            "NATS_SERVERS": endpoint,
            "LIVE_TEST_NATS_SERVER": str(binary),
        }
    else:
        dsn = f"postgresql://postgres:postgres@127.0.0.1:{port}/ua_live_tests"
        values = {"POSTGRES_DSN": dsn, "LIVE_TEST_POSTGRES_DSN": dsn}
    with Path(os.environ["GITHUB_ENV"]).open("a") as stream:
        stream.writelines(f"{key}={value}\n" for key, value in values.items())
    LOG.info("Started %s on loopback port %s", name, port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=("nats", "postgres"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    start(args.service)
