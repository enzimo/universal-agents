"""Canonical storage backend identifiers and defaults shared across layers.

Kept in ``ua_kernel`` so defaults, settings, and repository implementations
share backend names and default paths without upward package imports.
"""

from __future__ import annotations

from typing import Final

STORAGE_BACKEND_SQLITE: Final[str] = "sqlite"
STORAGE_BACKEND_POSTGRES: Final[str] = "postgres"
STORAGE_BACKEND_POSTGRESQL_ALIAS: Final[str] = "postgresql"
SUPPORTED_STORAGE_BACKENDS: Final[frozenset[str]] = frozenset(
    {STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_POSTGRES}
)
ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV: Final[str] = "ACTIVITY_COLLECTOR_POSTGRES_DSN"
DEFAULT_STORAGE_BACKEND: Final[str] = STORAGE_BACKEND_SQLITE
DEFAULT_SQLITE_STORAGE_PATH: Final[str] = "dbs/task_history.db"
DEFAULT_SQLITE_VECTOR_ENABLED: Final[bool] = True
DEFAULT_SQLITE_VECTOR_PROVIDER: Final[str] = "sqlite_vec"
DEFAULT_SQLITE_VECTOR_REQUIRE_EXTENSION: Final[bool] = True
