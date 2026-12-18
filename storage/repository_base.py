"""Shared SQLite/PostgreSQL repository lifecycle mixins, dual-backend base, and backend factory."""

from __future__ import annotations

import logging
import sqlite3
from typing import Any, Callable, TypeVar

from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE

from .config import StorageSettings
from .postgres_connection import (
    PostgresConnection,
    connect_postgres,
    ensure_storage_parent_dir,
    validate_postgres_connection,
)
from .runtime import describe_storage_capabilities, require_repository_backend
from .sql_dialect import POSTGRES, SQLITE, SqlDialect
from .sqlite_connection import connect_sqlite

_RepoT = TypeVar("_RepoT")


class SqliteRepositoryMixin:
    """Reusable SQLite initialization and connection wiring for twin relational repositories.

    Subclasses inherit ``_dialect = SQLITE``, ``self._db_path``, ``self._logger``,
    and ``_connect()`` while configuring optional SQLite connection flags via
    ``_sqlite_row_factory`` and ``_sqlite_defer_flush``.
    """

    _dialect: SqlDialect = SQLITE
    _sqlite_row_factory: Any = None
    _sqlite_defer_flush: bool = False
    _db_path: str
    _logger: logging.Logger

    def __init__(self, db_path: str, logger: logging.Logger | None = None) -> None:
        self._db_path = db_path
        self._logger = logger or logging.getLogger(self.__class__.__module__)
        self._init_schema()

    def _init_schema(self) -> None:
        raise NotImplementedError

    def _connect(self) -> Any:
        if self._sqlite_row_factory is not None and self._sqlite_defer_flush:
            return connect_sqlite(
                self._db_path,
                logger=self._logger,
                row_factory=self._sqlite_row_factory,
                defer_flush=True,
            )
        if self._sqlite_row_factory is not None:
            return connect_sqlite(
                self._db_path,
                logger=self._logger,
                row_factory=self._sqlite_row_factory,
            )
        if self._sqlite_defer_flush:
            return connect_sqlite(
                self._db_path,
                logger=self._logger,
                defer_flush=True,
            )
        return connect_sqlite(self._db_path, logger=self._logger)


class PostgresRepositoryMixin:
    """Reusable PostgreSQL initialization and connection wiring for twin relational repositories.

    Subclasses inherit ``_dialect = POSTGRES``, ``self._dsn``, ``self._db_path = ""``,
    ``self._logger``, startup validation via ``validate_postgres_connection``, and
    ``_connect()`` with optional ``_postgres_write_lock_key``.
    """

    _dialect: SqlDialect = POSTGRES
    _postgres_write_lock_key: int | None = None
    _dsn: str
    _db_path: str
    _logger: logging.Logger

    def __init__(self, dsn: str, logger: logging.Logger | None = None) -> None:
        self._dsn = dsn
        self._db_path = ""
        self._logger = logger or logging.getLogger(self.__class__.__module__)
        validate_postgres_connection(self._dsn)
        self._init_schema()

    def _init_schema(self) -> None:
        raise NotImplementedError

    def _connect(self) -> PostgresConnection:
        if self._postgres_write_lock_key is not None:
            return connect_postgres(self._dsn, write_lock_key=self._postgres_write_lock_key)
        return connect_postgres(self._dsn)


class DualBackendStore:
    """Shared base for single-class repositories backed by ``StorageSettings`` on SQLite or PostgreSQL."""

    _sqlite_row_factory: Any = sqlite3.Row
    _postgres_write_lock_key: int | None = None
    settings: StorageSettings
    dialect: SqlDialect

    def _init_storage(
        self,
        settings: StorageSettings,
        *,
        missing_storage_message: str = "Storage repository requires configured SQLite or PostgreSQL storage.",
        ensure_parent_dir: bool = True,
    ) -> None:
        self.settings = settings
        self.dialect = POSTGRES if settings.postgres_dsn else SQLITE
        if not settings.postgres_dsn and not settings.sqlite_path:
            raise ValueError(missing_storage_message)
        if ensure_parent_dir and not settings.postgres_dsn:
            ensure_storage_parent_dir(settings.sqlite_path)

    def _connect(self) -> Any:
        if self.settings.postgres_dsn:
            if self._postgres_write_lock_key is not None:
                return connect_postgres(
                    self.settings.postgres_dsn,
                    write_lock_key=self._postgres_write_lock_key,
                )
            return connect_postgres(self.settings.postgres_dsn)
        if self._sqlite_row_factory is not None:
            return connect_sqlite(str(self.settings.sqlite_path), row_factory=self._sqlite_row_factory)
        return connect_sqlite(str(self.settings.sqlite_path))


def create_backend_repository(
    storage_settings: StorageSettings,
    *,
    repository_name: str,
    sqlite_cls: Callable[..., _RepoT],
    postgres_cls: Callable[..., _RepoT],
    capability_attr: str = "supports_runtime_repositories",
    logger: logging.Logger | None = None,
    **extra_kwargs: Any,
) -> _RepoT:
    """Validate backend capability and instantiate the SQLite or PostgreSQL repository implementation."""

    capabilities = describe_storage_capabilities(storage_settings)
    require_repository_backend(
        storage_settings,
        repository_name=repository_name,
        capability_supported=bool(getattr(capabilities, capability_attr)),
    )
    if storage_settings.backend == STORAGE_BACKEND_SQLITE and storage_settings.sqlite_path:
        return sqlite_cls(storage_settings.sqlite_path, logger=logger, **extra_kwargs)
    if storage_settings.backend == STORAGE_BACKEND_POSTGRES and storage_settings.postgres_dsn:
        return postgres_cls(storage_settings.postgres_dsn, logger=logger, **extra_kwargs)
    raise NotImplementedError(
        f"{repository_name} has no implementation for backend {storage_settings.backend!r}."
    )


__all__ = [
    "DualBackendStore",
    "PostgresRepositoryMixin",
    "SqliteRepositoryMixin",
    "create_backend_repository",
]
