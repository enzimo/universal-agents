"""Stable version 1 identifiers for gateway-delivered notification semantics."""

MODEL_PROVIDER_FAILOVER_NOTIFICATION_REASON = "model_provider_failover"
CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON = "conversation_summary_trimmed"

SYSTEM_NOTIFICATION_REASONS = frozenset(
    {
        MODEL_PROVIDER_FAILOVER_NOTIFICATION_REASON,
        CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON,
    }
)
