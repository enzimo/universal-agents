from __future__ import annotations


import logging

from time_presentation import format_user_date, format_user_timestamp, resolve_user_timezone


def test_format_user_timestamp_logs_invalid_input_without_exposing_raw_value(
    caplog,
) -> None:
    result = format_user_timestamp(
        "not-a-timestamp",
        timezone_name="Not/A-Timezone",
    )

    assert result == "Unavailable"
    assert "event=user_timestamp_parse_failed" in caplog.text


def test_format_user_timestamp_logs_invalid_timezone_and_uses_utc(caplog) -> None:
    result = format_user_timestamp(
        "2026-08-03T21:21:01Z",
        timezone_name="Not/A-Timezone",
    )

    assert result == "Aug 3, 2026 at 9:21:01 PM UTC"
    assert "event=user_timezone_invalid" in caplog.text


def test_format_user_date_renders_local_date_and_handles_missing_or_invalid(caplog) -> None:
    assert format_user_date("2026-11-04T02:00:00Z", timezone_name="America/New_York") == "Nov 3, 2026"
    assert format_user_date("2026-11-04T02:00:00Z", timezone_name=None) == "Nov 4, 2026"
    assert format_user_date(None, timezone_name="UTC") == "-"
    assert format_user_date("   ", timezone_name="UTC", empty="N/A") == "N/A"
    assert format_user_date("not-a-date", timezone_name="UTC") == "Unavailable"
    assert "event=user_timestamp_parse_failed" in caplog.text


def test_resolve_user_timezone_logs_once_when_reused_by_format_user_date(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        zone = resolve_user_timezone("Not/A-Timezone")
        first = format_user_date("2026-11-04T02:00:00Z", display_timezone=zone)
        second = format_user_date("2026-12-16T01:00:00Z", display_timezone=zone)

    assert first == "Nov 4, 2026"
    assert second == "Dec 16, 2026"
    invalid_warnings = [
        record for record in caplog.records if "event=user_timezone_invalid" in record.getMessage()
    ]
    assert len(invalid_warnings) == 1
