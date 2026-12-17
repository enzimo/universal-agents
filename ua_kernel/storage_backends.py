"""Canonical storage backend identifiers shared across layers.

Kept in ``ua_kernel`` so defaults, settings, and repository implementations
share backend names without upward package imports.
"""

STORAGE_BACKEND_SQLITE = "sqlite"
STORAGE_BACKEND_POSTGRES = "postgres"
STORAGE_BACKEND_POSTGRESQL_ALIAS = "postgresql"
SUPPORTED_STORAGE_BACKENDS = frozenset(
    {STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_POSTGRES}
)
ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV = "ACTIVITY_COLLECTOR_POSTGRES_DSN"
