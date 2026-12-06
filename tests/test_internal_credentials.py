
from internal_credentials import (
    InternalCredentialRequest,
    generate_internal_credentials,
)


def test_generate_internal_credentials_includes_owned_service_secrets() -> None:
    generated = generate_internal_credentials(
        InternalCredentialRequest(
            instance_name="My Bot",
            storage_backend="postgres",
            include_nats_credentials=True,
        )
    )

    assert generated["NATS_USER"] == "team_my_bot"
    assert generated["NATS_PASSWORD"].startswith("nats_")
    assert generated["POSTGRES_DSN"].startswith("postgresql://team_my_bot:")
    assert generated["ACTIVITY_COLLECTOR_USER_TOKEN"].startswith("acu_")
    assert generated["ACTIVITY_COLLECTOR_ADMIN_TOKEN"].startswith("aca_")
    assert generated["ACTIVITY_COLLECTOR_INGEST_TOKEN"].startswith("aci_")
    assert generated["WEB_CHAT_AUTH_TOKEN"].startswith("uaweb_")
    assert generated["SECURE_TOOL_BROKER_TOKEN"].startswith("stb_")
    assert generated["GOG_KEYRING_PASSWORD"].startswith("gog_")


def test_generate_internal_credentials_preserves_file_secret_surfaces() -> None:
    generated = generate_internal_credentials(
        InternalCredentialRequest(
            instance_name="My Bot",
            storage_backend="postgres",
            include_nats_credentials=True,
        ),
        existing={
            "NATS_PASSWORD_FILE": "/run/secrets/nats_password",
            "POSTGRES_DSN_FILE": "/run/secrets/postgres_dsn",
            "ACTIVITY_COLLECTOR_USER_TOKEN_FILE": "/run/secrets/activity_user",
            "ACTIVITY_COLLECTOR_INGEST_TOKEN_FILE": "/run/secrets/activity_ingest",
            "WEB_CHAT_AUTH_TOKEN_FILE": "/run/secrets/web_chat",
            "SECURE_TOOL_BROKER_TOKEN_FILE": "/run/secrets/broker_token",
            "GOG_KEYRING_PASSWORD_FILE": "/run/secrets/gog_keyring",
        },
    )

    assert generated["NATS_USER"] == "team_my_bot"
    assert "NATS_PASSWORD" not in generated
    assert "POSTGRES_DSN" not in generated
    assert "ACTIVITY_COLLECTOR_USER_TOKEN" not in generated
    assert generated["ACTIVITY_COLLECTOR_ADMIN_TOKEN"].startswith("aca_")
    assert "ACTIVITY_COLLECTOR_INGEST_TOKEN" not in generated
    assert "WEB_CHAT_AUTH_TOKEN" not in generated
    assert "SECURE_TOOL_BROKER_TOKEN" not in generated
    assert "GOG_KEYRING_PASSWORD" not in generated


def test_generate_internal_credentials_replaces_guest_nats_fallback() -> None:
    generated = generate_internal_credentials(
        InternalCredentialRequest(
            instance_name="My Bot",
            include_nats_credentials=True,
        ),
        existing={
            "NATS_USER": "guest",
            "NATS_PASSWORD": "guest",
        },
    )

    assert generated["NATS_USER"] == "team_my_bot"
    assert generated["NATS_PASSWORD"] != "guest"
