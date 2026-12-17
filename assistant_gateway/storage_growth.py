"""Status page storage growth findings with ``StorageLevels`` (Growth Survey PR 5).

Four thresholded growth/bloat findings, each emitting one silent administrator
Inbox notice on level entry via ``StatusPage.notify_new_problems`` (through
``GROWTH_FINDING_PREFIX`` in ``storage_capacity.tells_administrators``), never
repeating across restarts/rechecks while the condition holds and never sending
chat messages:

1. **Database size (>= 10 GB, and doublings 20/40/80 GB...) + top-10 tables:**
   SQLite (file + ``-wal``) uses ``dbstat`` joined with ``sqlite_master`` (so
   table and index bytes sum together, matching PostgreSQL's
   ``pg_total_relation_size``) with a safe non-virtual-table fallback when
   ``dbstat`` is absent; PostgreSQL uses ``pg_total_relation_size``.
2. **Knowledge base size (>= 10,000 pages or >= 1 GB of page + revision text)**
   plus a ``NOTE`` finding listing high-revision pages (>= 20 revisions,
   anonymizing personal pages by opaque ``page_id``).
3. **``exports/`` + ``import/`` combined size (>= 5 GB):** measured via
   symlink-safe ``ua_kernel.safe_open.folder_bytes`` without ever deleting
   user archive files.
4. **SQLite free-page bloat:** any SQLite database still in ``auto_vacuum=NONE``
   with ``freelist_count / page_count > 0.30`` and file size > 10 MB, with
   clear ``assistant_cli.py storage compact`` instructions.

Expensive inspections (top-10 table scans and full KB text-byte scans) are
TTL-cached in memory (1 hour by default, injectable/0 in tests) with a
single-flight lock so 5-minute Status polls and concurrent refreshes do not
repeat heavy scans (C01). All SQLite inspections open read-only URIs with
``PRAGMA query_only = ON`` and a bounded busy timeout; KB queries run under
``read_only_repositories()`` so disabled features never create tables (C02).
"""

from __future__ import annotations

import hashlib
import logging
import math
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Final, Generic, Iterable, Protocol, Sequence, TypeVar

from ua_kernel import safe_open
from assistant_gateway.storage_usage import GIGABYTE, readable_bytes
from custom_messages.contracts.status_v1 import StatusFindingV1, StatusSeverity
from knowledge_base.milestones import public_page_label
from custom_messages.records.knowledge import KnowledgeBaseStats
from ua_kernel.knowledge.vocabulary import LOWEST_REVISION_MILESTONE
from ua_kernel.instance_layout import EXPORTS_DIRNAME, IMPORT_DIRNAME, InstanceLayout
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.config import StorageSettings
from storage.knowledge_repository import create_knowledge_repository
from storage.postgres_connection import connect_postgres, redact_postgres_dsn
from storage.read_only import read_only_repositories
from storage.sqlite_connection import connect_sqlite

logger = logging.getLogger(__name__)

SOURCE: Final = "gateway"
STORAGE_GROWTH_SOURCE: Final = "storage growth checks"
GROWTH_FINDING_PREFIX: Final = "storage_growth:"
HIGH_REVISION_FINDING_ID: Final = "knowledge_high_revision_pages"

DATABASE_SIZE_THRESHOLD_BYTES: Final = 10 * GIGABYTE
KB_PAGE_COUNT_THRESHOLD: Final = 10_000
KB_TEXT_BYTES_THRESHOLD: Final = 1 * GIGABYTE
EXPORTS_IMPORT_THRESHOLD_BYTES: Final = 5 * GIGABYTE
SQLITE_FREE_PAGE_PERCENT_THRESHOLD: Final = 30
SQLITE_FREE_PAGE_RATIO_THRESHOLD: Final = 0.30
SQLITE_BLOAT_MIN_BYTES: Final = 10 * 10**6  # 10 MB so tiny empty test DBs never trigger noise

TOP_TABLES_LIMIT: Final = 10
HIGH_REVISION_DETAILS_LIMIT: Final = 20
DEFAULT_EXPENSIVE_SCAN_TTL_SECONDS: Final = 3600.0
_READ_ONLY_SQLITE_TIMEOUT_SECONDS: Final = 5.0
_DB_SIZE_KEY_PREFIX: Final = "db_size:"
_KB_SIZE_KEY: Final = "kb_size"
_EXPORTS_IMPORT_KEY: Final = "exports_import_size"
_SQLITE_FREE_PAGES_KEY_PREFIX: Final = "sqlite_free_pages:"

_T = TypeVar("_T")


class LevelsTracker(Protocol):
    """Subset of ``storage_capacity.StorageLevels`` used here (keeps imports strictly one-way)."""

    def track_one(
        self, readings: Iterable[tuple[str, float]], *, threshold: int, now: datetime
    ) -> dict[str, datetime]: ...

    def keys_with_prefix(self, prefix: str) -> list[str]: ...


@dataclass(frozen=True)
class TableSizeReport:
    """Top largest tables in a database, with whether the SQLite non-dbstat fallback was used."""

    tables: tuple[tuple[str, int], ...]
    approximate: bool = False


@dataclass(frozen=True)
class SqliteFreePageStats:
    """Read-only SQLite auto_vacuum and free-page snapshot for one database file."""

    auto_vacuum: int  # 0=NONE, 1=FULL, 2=INCREMENTAL
    page_count: int
    freelist_count: int
    page_size: int
    file_bytes: int

    @property
    def free_ratio(self) -> float:
        return (self.freelist_count / self.page_count) if self.page_count > 0 else 0.0

    @property
    def reclaimable_bytes(self) -> int:
        return self.freelist_count * self.page_size


@dataclass(frozen=True)
class DatabaseGrowthTarget:
    """One deduplicated database (SQLite file or PostgreSQL DB) inspected for growth and bloat."""

    key: str
    label: str
    backend: str
    size_bytes: int | None
    location: str
    top_tables: Callable[[], TableSizeReport]
    sqlite_free_pages: Callable[[], SqliteFreePageStats | None] | None = None


@dataclass(frozen=True)
class ExportsImportSizes:
    """Symlink-safe regular-file totals of ``exports/`` and ``import/``."""

    exports_bytes: int
    import_bytes: int

    @property
    def total(self) -> int:
        return self.exports_bytes + self.import_bytes


class _TtlCache(Generic[_T]):
    """Thread-safe TTL cache with per-key single-flight serialization so refreshes never stampede (C01)."""

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_EXPENSIVE_SCAN_TTL_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = max(0.0, float(ttl_seconds))
        self._monotonic = monotonic
        self._guard = threading.Lock()
        self._entries: dict[str, tuple[float, _T]] = {}
        self._key_locks: dict[str, threading.Lock] = {}

    def get_or_compute(self, key: str, loader: Callable[[], _T]) -> _T:
        if self._ttl_seconds <= 0.0:
            return loader()
        now = self._monotonic()
        with self._guard:
            cached = self._entries.get(key)
            if cached is not None and now - cached[0] < self._ttl_seconds:
                return cached[1]
            key_lock = self._key_locks.setdefault(key, threading.Lock())
        with key_lock:
            now = self._monotonic()
            with self._guard:
                cached = self._entries.get(key)
                if cached is not None and now - cached[0] < self._ttl_seconds:
                    return cached[1]
            value = loader()
            with self._guard:
                self._entries[key] = (self._monotonic(), value)
            return value


# -- Read-only SQLite / PostgreSQL inspection helpers -------------------------------------------


def _open_sqlite_readonly(path: Path) -> sqlite3.Connection:
    """Open an existing SQLite database strictly read-only via the shared helper with bounded timeout (C01)."""

    with read_only_repositories():
        return connect_sqlite(str(path), busy_timeout_ms=int(_READ_ONLY_SQLITE_TIMEOUT_SECONDS * 1000))


def _quote_sqlite_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _sqlite_file_size(path: Path) -> int:
    total = 0
    for suffix in ("", "-wal"):
        try:
            total += Path(f"{path}{suffix}").stat().st_size
        except OSError:
            continue
    return total


def sqlite_top_tables(path: Path, *, limit: int = TOP_TABLES_LIMIT) -> TableSizeReport:
    """Top ``limit`` tables by bytes in a SQLite file using ``dbstat`` with a safe fallback (C03)."""

    conn = _open_sqlite_readonly(path)
    try:
        try:
            rows = conn.execute(
                """
                SELECT COALESCE(m.tbl_name, d.name) AS table_name, SUM(d.pgsize) AS bytes
                FROM dbstat d
                LEFT JOIN sqlite_master m ON m.name = d.name AND m.type IN ('table', 'index')
                WHERE COALESCE(m.tbl_name, d.name) NOT LIKE 'sqlite_%'
                GROUP BY table_name
                ORDER BY bytes DESC, table_name ASC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return TableSizeReport(
                tables=tuple((str(r[0]), int(r[1] or 0)) for r in rows if r[0]),
                approximate=False,
            )
        except sqlite3.OperationalError as exc:
            logger.warning(
                "SQLite dbstat virtual table is unavailable; using approximate non-virtual table scan fallback. "
                "event=sqlite_dbstat_unavailable path=%s error=%s",
                path,
                exc,
            )
            return _sqlite_top_tables_fallback(conn, limit=limit)
    finally:
        conn.close()


def _sqlite_top_tables_fallback(conn: sqlite3.Connection, *, limit: int) -> TableSizeReport:
    """Safe fallback when ``dbstat`` is absent: skips virtual tables (vec0/FTS5) and isolates per-table errors (C03)."""

    table_rows = conn.execute(
        """
        SELECT name FROM sqlite_master
        WHERE type = 'table'
          AND name NOT LIKE 'sqlite_%'
          AND UPPER(TRIM(COALESCE(sql, ''))) NOT LIKE 'CREATE VIRTUAL TABLE%'
        ORDER BY name ASC
        """
    ).fetchall()
    measured: list[tuple[str, int]] = []
    for (raw_name,) in table_rows:
        name = str(raw_name)
        quoted = _quote_sqlite_ident(name)
        try:
            cols = [str(col[1]) for col in conn.execute(f"PRAGMA table_info({quoted})").fetchall() if col[1]]
            if cols:
                expr = " + ".join(f"COALESCE(LENGTH(CAST({_quote_sqlite_ident(c)} AS BLOB)), 0)" for c in cols)
                row = conn.execute(f"SELECT COALESCE(SUM({expr}), 0) FROM {quoted}").fetchone()
            else:
                row = conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()
            measured.append((name, int(row[0] or 0) if row else 0))
        except sqlite3.OperationalError as exc:
            logger.warning(
                "Skipped unreadable SQLite table during fallback size scan. "
                "event=sqlite_table_size_skipped table=%s error=%s",
                name,
                exc,
            )
            continue
    measured.sort(key=lambda item: (-item[1], item[0]))
    return TableSizeReport(tables=tuple(measured[: int(limit)]), approximate=True)


def postgres_top_tables(dsn: str, *, limit: int = TOP_TABLES_LIMIT) -> TableSizeReport:
    """Top ``limit`` user tables by ``pg_total_relation_size`` on PostgreSQL."""

    with read_only_repositories(), connect_postgres(dsn) as conn:
        rows = conn.execute(
            """
            SELECT c.relname AS table_name, pg_total_relation_size(c.oid) AS bytes
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE c.relkind IN ('r', 'p', 'm')
              AND n.nspname NOT IN ('pg_catalog', 'information_schema')
              AND n.nspname NOT LIKE 'pg_toast%'
            ORDER BY bytes DESC, table_name ASC
            LIMIT %s
            """,
            (int(limit),),
        ).fetchall()
    return TableSizeReport(
        tables=tuple((str(r[0]), int(r[1] or 0)) for r in rows if r[0]),
        approximate=False,
    )


def inspect_sqlite_free_pages(path: Path) -> SqliteFreePageStats | None:
    """Read-only ``auto_vacuum``, ``page_count``, ``freelist_count``, and ``page_size`` for an existing SQLite DB."""

    if not path.is_file():
        return None
    try:
        file_bytes = path.stat().st_size
    except OSError:
        return None
    conn = _open_sqlite_readonly(path)
    try:
        av = conn.execute("PRAGMA auto_vacuum").fetchone()
        pc = conn.execute("PRAGMA page_count").fetchone()
        fc = conn.execute("PRAGMA freelist_count").fetchone()
        ps = conn.execute("PRAGMA page_size").fetchone()
    finally:
        conn.close()
    return SqliteFreePageStats(
        auto_vacuum=int(av[0]) if av and av[0] is not None else 0,
        page_count=int(pc[0]) if pc and pc[0] is not None else 0,
        freelist_count=int(fc[0]) if fc and fc[0] is not None else 0,
        page_size=int(ps[0]) if ps and ps[0] is not None else 0,
        file_bytes=file_bytes,
    )


def measure_knowledge_base_stats(team_id: str, storage_settings: StorageSettings) -> KnowledgeBaseStats:
    """Read-only KB page count, text bytes, and high-revision pages without creating tables (C02)."""

    if not storage_settings.postgres_dsn:
        if not storage_settings.sqlite_path or not Path(storage_settings.sqlite_path).is_file():
            return KnowledgeBaseStats(page_count=0, text_bytes=0, high_revision_pages=(), high_revision_count=0)
    with read_only_repositories():
        repo = create_knowledge_repository(storage_settings)
        return repo.knowledge_base_stats(team_id=team_id, min_revision=LOWEST_REVISION_MILESTONE, high_revision_limit=50)


def measure_exports_and_import_sizes(layout: InstanceLayout) -> ExportsImportSizes:
    """Measure ``exports/`` and ``import/`` without following symlinks and without deleting anything."""

    return ExportsImportSizes(
        exports_bytes=_safe_root_folder_bytes(layout.root, EXPORTS_DIRNAME),
        import_bytes=_safe_root_folder_bytes(layout.root, IMPORT_DIRNAME),
    )


def _safe_root_folder_bytes(root: Path, dirname: str) -> int:
    try:
        return safe_open.folder_bytes(root, (dirname,))
    except safe_open.UnsafePath as exc:
        if exc.reason not in {safe_open.REASON_LINK, safe_open.REASON_NOT_DIRECTORY}:
            raise
        logger.warning(
            "An archive folder could not be measured because it is a link or not a folder. "
            "event=storage_growth_folder_unmeasured folder=%s reason=%s",
            dirname,
            exc.reason,
        )
        return 0


def _sqlite_key(name: str) -> str:
    return name.lower().replace(" ", "_")


def _postgres_identity(dsn: str) -> str:
    """Canonical non-secret identity (host/hostaddr, port, dbname) so credential or option changes keep keys stable."""

    from psycopg import Error as PsycopgError
    from psycopg.conninfo import conninfo_to_dict

    try:
        params = conninfo_to_dict(dsn)
    except PsycopgError:
        return redact_postgres_dsn(dsn)
    host = str(params.get("host") or "").strip().lower()
    hostaddr = str(params.get("hostaddr") or "").strip().lower()
    port = str(params.get("port") or "5432").strip()
    dbname = str(params.get("dbname") or "").strip()
    return f"host={host}|hostaddr={hostaddr}|port={port}|dbname={dbname}"


def _postgres_key(names: list[str], identity: str) -> str:
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:10]
    return f"postgres_{'_'.join(_sqlite_key(n) for n in names[:2])}_{digest}"


def discover_database_growth_targets(
    stores: Iterable[tuple[str, StorageSettings]],
) -> list[DatabaseGrowthTarget]:
    """Build deduplicated database growth targets (by resolved SQLite path or canonical Postgres identity)."""

    sqlite_groups: dict[Path, list[str]] = {}
    postgres_groups: dict[str, tuple[str, list[str]]] = {}
    for name, settings in stores:
        if settings.backend == STORAGE_BACKEND_SQLITE and settings.sqlite_path:
            raw_path = Path(settings.sqlite_path).expanduser()
            if not raw_path.is_file() and not Path(f"{raw_path}-wal").is_file():
                continue
            resolved = raw_path.resolve()
            sqlite_groups.setdefault(resolved, []).append(name)
        elif settings.backend == STORAGE_BACKEND_POSTGRES and settings.postgres_dsn:
            identity = _postgres_identity(settings.postgres_dsn)
            group = postgres_groups.get(identity)
            if group is None:
                postgres_groups[identity] = (settings.postgres_dsn, [name])
            else:
                group[1].append(name)

    targets: list[DatabaseGrowthTarget] = []
    for path, names in sqlite_groups.items():
        size = _sqlite_file_size(path)
        if size <= 0:
            continue
        label = " and ".join(names)
        key = _sqlite_key(names[0]) if len(names) == 1 else _sqlite_key("_".join(names))
        targets.append(
            DatabaseGrowthTarget(
                key=key,
                label=label,
                backend=STORAGE_BACKEND_SQLITE,
                size_bytes=size,
                location=str(path),
                top_tables=lambda p=path: sqlite_top_tables(p),  # type: ignore[misc]
                sqlite_free_pages=lambda p=path: inspect_sqlite_free_pages(p),  # type: ignore[misc]
            )
        )
    for identity, (dsn, names) in postgres_groups.items():
        measured = _postgres_database_size(dsn, names)
        if measured is not None and measured <= 0:
            continue
        targets.append(
            DatabaseGrowthTarget(
                key=_postgres_key(names, identity),
                label=" and ".join(names),
                backend=STORAGE_BACKEND_POSTGRES,
                size_bytes=measured,
                location="PostgreSQL",
                top_tables=lambda d=dsn: postgres_top_tables(d),  # type: ignore[misc]
                sqlite_free_pages=None,
            )
        )
    return targets


def _postgres_database_size(dsn: str, names: list[str]) -> int | None:
    try:
        with read_only_repositories(), connect_postgres(dsn) as conn:
            row = conn.execute("SELECT pg_database_size(current_database())").fetchone()
    except Exception as exc:  # noqa: BLE001 - logged; other databases still checked
        logger.warning(
            "Could not read PostgreSQL database size for growth check. "
            "event=storage_growth_postgres_size_failed stores=%s error=%s",
            ",".join(names),
            type(exc).__name__,
        )
        return None
    return int(row[0]) if row and row[0] is not None else None


# -- Growth evaluator ---------------------------------------------------------------------------


def _tier_gb_from_key(key: str, prefix: str) -> int | None:
    suffix = key.removeprefix(prefix)
    if not suffix.endswith("gb"):
        return None
    try:
        value = int(suffix[:-2])
    except ValueError:
        return None
    return value if value > 0 else None


def _doubling_tiers_gb(size_bytes: int, *, base_gb: int = 10) -> list[int]:
    """All doubling tiers (10, 20, 40, 80...) at or below ``size_bytes``."""

    base_bytes = base_gb * GIGABYTE
    if size_bytes < base_bytes:
        return []
    max_k = int(math.floor(math.log2(size_bytes / base_bytes)))
    return [base_gb * (2**k) for k in range(max_k + 1)]


def _parse_db_size_finding_id(finding_id: str) -> tuple[str, int, datetime] | None:
    """Parse ``storage_growth:db_size:<key>:<tier>gb:<YYYYMMDDTHHMMSSZ>`` into ``(key, tier_gb, since)``."""

    prefix = f"{GROWTH_FINDING_PREFIX}{_DB_SIZE_KEY_PREFIX}"
    if not finding_id.startswith(prefix):
        return None
    parts = finding_id.removeprefix(prefix).rsplit(":", 2)
    if len(parts) != 3:
        return None
    key, tier_token, stamp_text = parts
    if not key or not tier_token.endswith("gb"):
        return None
    try:
        tier_gb = int(tier_token[:-2])
        since = datetime.strptime(stamp_text, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return (key, tier_gb, since) if tier_gb > 0 else None


def is_lower_db_size_tier_of_previous(finding_id: str, previous: frozenset[str]) -> bool:
    """True when ``finding_id`` is a lower (or equal) DB-size doubling tier of a previously active finding.

    Prevents shrinking a database from e.g. 25 GB to 15 GB from sending a spurious
    "passed 10 GB" Inbox notice while keeping Status showing the current 10 GB finding.
    """

    parsed = _parse_db_size_finding_id(finding_id)
    if parsed is None:
        return False
    key, tier_gb, since = parsed
    for prev_id in previous:
        prev = _parse_db_size_finding_id(prev_id)
        if prev is not None and prev[0] == key and prev[1] >= tier_gb and since <= prev[2]:
            return True
    return False


def _mark_unavailable(unavailable: list[str] | None) -> None:
    if unavailable is not None and STORAGE_GROWTH_SOURCE not in unavailable:
        unavailable.append(STORAGE_GROWTH_SOURCE)


class StorageGrowth:
    """Evaluates the four storage growth/bloat findings and high-revision KB listing for Status."""

    def __init__(
        self,
        *,
        database_targets: Callable[[], Sequence[DatabaseGrowthTarget]] | None = None,
        knowledge_stats: Callable[[], KnowledgeBaseStats] | None = None,
        exports_import: Callable[[], ExportsImportSizes] | None = None,
        expensive_scan_ttl_seconds: float = DEFAULT_EXPENSIVE_SCAN_TTL_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._database_targets = database_targets
        self._knowledge_stats = knowledge_stats
        self._exports_import = exports_import
        self._table_cache: _TtlCache[TableSizeReport] = _TtlCache(
            ttl_seconds=expensive_scan_ttl_seconds, monotonic=monotonic
        )
        self._kb_cache: _TtlCache[KnowledgeBaseStats] = _TtlCache(
            ttl_seconds=expensive_scan_ttl_seconds, monotonic=monotonic
        )

    def findings(
        self,
        levels: LevelsTracker,
        *,
        now: datetime,
        unavailable: list[str] | None = None,
    ) -> list[StatusFindingV1]:
        """Run each configured growth check independently, preserving levels on transient failures."""

        results: list[StatusFindingV1] = []
        if self._database_targets is not None:
            try:
                targets = list(self._database_targets())
            except Exception:  # noqa: BLE001 - isolate failure; other growth checks still run
                logger.exception(
                    "Discovering databases for growth checks failed. event=storage_growth_check_failed check=databases"
                )
                _mark_unavailable(unavailable)
                targets = []
            for target in targets:
                self._check_database_size(target, levels, now, results, unavailable)
                self._check_sqlite_free_pages(target, levels, now, results, unavailable)

        if self._knowledge_stats is not None:
            self._check_knowledge_base(levels, now, results, unavailable)

        if self._exports_import is not None:
            self._check_exports_import(levels, now, results, unavailable)

        return results

    def _check_database_size(
        self,
        target: DatabaseGrowthTarget,
        levels: LevelsTracker,
        now: datetime,
        out: list[StatusFindingV1],
        unavailable: list[str] | None = None,
    ) -> None:
        size_bytes = target.size_bytes
        if size_bytes is None:
            _mark_unavailable(unavailable)
            return
        try:
            prefix = f"{_DB_SIZE_KEY_PREFIX}{target.key}:"
            tracked_tiers = {
                tier
                for key in levels.keys_with_prefix(prefix)
                if (tier := _tier_gb_from_key(key, prefix)) is not None
            }
            crossed_tiers = set(_doubling_tiers_gb(size_bytes))
            # Include all tiers up to the highest crossed/tracked tier so jumping directly to e.g. 25 GB
            # enters both 10 GB and 20 GB at the same timestamp (C06), and shrinking releases all higher tiers.
            tiers = sorted(tracked_tiers | crossed_tiers)
            if not tiers:
                return
            readings = [
                (f"{prefix}{tier_gb}gb", 100.0 * size_bytes / (tier_gb * GIGABYTE))
                for tier_gb in tiers
            ]
            active = levels.track_one(readings, threshold=100, now=now)
            if not active:
                return
            highest_tier_gb = max(
                tier for key in active if (tier := _tier_gb_from_key(key, prefix)) is not None
            )
            since = active[f"{prefix}{highest_tier_gb}gb"]
            cache_key = f"{target.key}:{target.location}:{highest_tier_gb}"
            try:
                table_report = self._table_cache.get_or_compute(cache_key, target.top_tables)
            except Exception as exc:  # noqa: BLE001 - still emit the DB size finding if top-tables fails
                error_detail = type(exc).__name__ if target.backend == STORAGE_BACKEND_POSTGRES else str(exc)
                logger.warning(
                    "Could not inspect largest tables for database growth finding. "
                    "event=storage_growth_top_tables_failed db=%s error=%s",
                    target.key,
                    error_detail,
                )
                table_report = TableSizeReport(tables=())
            out.append(
                database_size_finding(
                    target=target,
                    tier_gb=highest_tier_gb,
                    since=since,
                    table_report=table_report,
                )
            )
        except Exception:  # noqa: BLE001 - isolate failure; preserve stored levels
            logger.exception(
                "Checking database size threshold failed. event=storage_growth_check_failed check=db_size db=%s",
                target.key,
            )
            _mark_unavailable(unavailable)

    def _check_sqlite_free_pages(
        self,
        target: DatabaseGrowthTarget,
        levels: LevelsTracker,
        now: datetime,
        out: list[StatusFindingV1],
        unavailable: list[str] | None = None,
    ) -> None:
        if target.sqlite_free_pages is None:
            return
        try:
            stats = target.sqlite_free_pages()
            if stats is None:
                return
            level_key = f"{_SQLITE_FREE_PAGES_KEY_PREFIX}{target.key}"
            if (
                stats.auto_vacuum != 0
                or stats.page_count <= 0
                or stats.file_bytes <= SQLITE_BLOAT_MIN_BYTES
            ):
                levels.track_one([(level_key, 0.0)], threshold=SQLITE_FREE_PAGE_PERCENT_THRESHOLD, now=now)
                return
            ratio = stats.free_ratio
            percent = ratio * 100.0
            # Strictly > 30% triggers entry; exact 30.0% is clamped below 30 so it cannot enter
            # while still honoring the 3-point release hysteresis below 27%.
            reading = percent if ratio > SQLITE_FREE_PAGE_RATIO_THRESHOLD else min(percent, 29.99)
            active = levels.track_one([(level_key, reading)], threshold=SQLITE_FREE_PAGE_PERCENT_THRESHOLD, now=now)
            since = active.get(level_key)
            if since is not None:
                out.append(sqlite_free_pages_finding(target=target, stats=stats, since=since))
        except Exception:  # noqa: BLE001 - isolate failure; preserve stored levels
            logger.exception(
                "Checking SQLite free pages failed. event=storage_growth_check_failed check=sqlite_free_pages db=%s",
                target.key,
            )
            _mark_unavailable(unavailable)

    def _check_knowledge_base(
        self,
        levels: LevelsTracker,
        now: datetime,
        out: list[StatusFindingV1],
        unavailable: list[str] | None = None,
    ) -> None:
        assert self._knowledge_stats is not None
        try:
            stats = self._kb_cache.get_or_compute("kb_stats", self._knowledge_stats)
            reading = max(
                100.0 * stats.page_count / KB_PAGE_COUNT_THRESHOLD,
                100.0 * stats.text_bytes / KB_TEXT_BYTES_THRESHOLD,
            )
            active = levels.track_one([(_KB_SIZE_KEY, reading)], threshold=100, now=now)
            since = active.get(_KB_SIZE_KEY)
            if since is not None:
                out.append(knowledge_base_size_finding(stats=stats, since=since))
            if stats.total_high_revision_pages > 0:
                out.append(high_revision_pages_finding(stats=stats))
        except Exception:  # noqa: BLE001 - isolate failure; preserve stored levels
            logger.exception("Checking knowledge base growth failed. event=storage_growth_check_failed check=kb_size")
            _mark_unavailable(unavailable)

    def _check_exports_import(
        self,
        levels: LevelsTracker,
        now: datetime,
        out: list[StatusFindingV1],
        unavailable: list[str] | None = None,
    ) -> None:
        assert self._exports_import is not None
        try:
            sizes = self._exports_import()
            reading = 100.0 * sizes.total / EXPORTS_IMPORT_THRESHOLD_BYTES
            active = levels.track_one([(_EXPORTS_IMPORT_KEY, reading)], threshold=100, now=now)
            since = active.get(_EXPORTS_IMPORT_KEY)
            if since is not None:
                out.append(exports_import_size_finding(sizes=sizes, since=since))
        except Exception:  # noqa: BLE001 - isolate failure; preserve stored levels
            logger.exception(
                "Checking exports/ and import/ folder sizes failed. "
                "event=storage_growth_check_failed check=exports_import_size"
            )
            _mark_unavailable(unavailable)


# -- Finding builders ---------------------------------------------------------------------------


def database_size_finding(
    *,
    target: DatabaseGrowthTarget,
    tier_gb: int,
    since: datetime,
    table_report: TableSizeReport,
) -> StatusFindingV1:
    """WARNING finding when a database reaches 10 GB (or a doubling: 20, 40, 80 GB...), listing top-10 tables."""

    current_bytes = target.size_bytes if target.size_bytes is not None else 0
    tier_bytes = tier_gb * GIGABYTE
    next_tier_bytes = tier_bytes * 2
    detail_lines = [
        f"Database: {target.label} ({target.location})",
        f"Current size: {readable_bytes(current_bytes)} (crossed {readable_bytes(tier_bytes)} threshold; next alert at {readable_bytes(next_tier_bytes)})",
    ]
    if table_report.tables:
        header = (
            f"Top {len(table_report.tables)} largest tables (approximate text/blob scan; SQLite dbstat unavailable):"
            if table_report.approximate
            else f"Top {len(table_report.tables)} largest tables by bytes:"
        )
        detail_lines.append(header)
        for index, (table_name, size_bytes) in enumerate(table_report.tables, start=1):
            detail_lines.append(f"{index}. {table_name}: {readable_bytes(size_bytes)}")
    else:
        detail_lines.append("Top tables: unavailable")
    return StatusFindingV1(
        finding_id=f"{GROWTH_FINDING_PREFIX}db_size:{target.key}:{tier_gb}gb:{since.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}",
        severity=StatusSeverity.WARNING,
        title=f"{target.label} passed {readable_bytes(tier_bytes)}",
        summary=(
            f"{target.label} is currently {readable_bytes(current_bytes)} (crossed the "
            f"{readable_bytes(tier_bytes)} growth milestone). Technical Details lists the largest tables (up to "
            f"{TOP_TABLES_LIMIT}) so administrators can see what is driving database growth."
        ),
        action=(
            "Review the largest tables in Technical Details, check Settings > Team > File Retention for database "
            f"retention periods, and plan disk capacity ahead of the next milestone ({readable_bytes(next_tier_bytes)})."
        ),
        source=SOURCE,
        since=since,
        details="\n".join(detail_lines)[:2000],
    )


def knowledge_base_size_finding(*, stats: KnowledgeBaseStats, since: datetime) -> StatusFindingV1:
    """WARNING finding when the knowledge base crosses 10,000 pages or 1 GB of page + revision text."""

    triggers: list[str] = []
    if stats.page_count >= KB_PAGE_COUNT_THRESHOLD:
        triggers.append(f"{stats.page_count:,} pages (threshold {KB_PAGE_COUNT_THRESHOLD:,})")
    if stats.text_bytes >= KB_TEXT_BYTES_THRESHOLD:
        triggers.append(
            f"{readable_bytes(stats.text_bytes)} of page and revision text "
            f"(threshold {readable_bytes(KB_TEXT_BYTES_THRESHOLD)})"
        )
    reason = " and ".join(triggers) if triggers else f"{stats.page_count:,} pages, {readable_bytes(stats.text_bytes)}"
    details = [
        f"Total pages (active and archived): {stats.page_count:,}",
        f"Total page + revision text: {readable_bytes(stats.text_bytes)}",
        f"Pages with {LOWEST_REVISION_MILESTONE}+ revisions: {stats.total_high_revision_pages:,}",
    ]
    return StatusFindingV1(
        finding_id=f"{GROWTH_FINDING_PREFIX}kb_size:{since.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}",
        severity=StatusSeverity.WARNING,
        title="The knowledge base has grown large",
        summary=(
            f"The knowledge base reached {reason}. Every knowledge page revision is kept forever, so large page "
            "counts or heavily edited pages increase database size and team-transfer export size."
        ),
        action=(
            "Review high-revision pages on this Status page and in the Knowledge Curator's report, merge duplicate "
            "pages, archive obsolete topics, and ensure disk space is sized for ongoing growth."
        ),
        source=SOURCE,
        since=since,
        details="\n".join(details)[:2000],
    )


def high_revision_pages_finding(*, stats: KnowledgeBaseStats) -> StatusFindingV1:
    """NOTE finding listing knowledge pages at or above 20 revisions (personal pages anonymized)."""

    total = stats.total_high_revision_pages
    displayed = stats.high_revision_pages[:HIGH_REVISION_DETAILS_LIMIT]
    lines = [
        f"- {public_page_label(space=p.space, page_id=p.page_id, slug=p.slug, title=p.title, status=p.status)}: "
        f"{p.revision} revisions"
        for p in displayed
    ]
    remaining = max(0, total - len(displayed))
    if remaining > 0:
        lines.append(f"... and {remaining:,} more page(s)")
    return StatusFindingV1(
        finding_id=HIGH_REVISION_FINDING_ID,
        severity=StatusSeverity.NOTE,
        title=f"{total:,} knowledge page(s) have {LOWEST_REVISION_MILESTONE} or more revisions",
        summary=(
            f"{total:,} knowledge page(s) have reached at least {LOWEST_REVISION_MILESTONE} revisions. "
            "Every revision is kept forever; administrators also receive silent Inbox notices at 20, 50, and 100 "
            "revisions per page."
        ),
        action=(
            "Review the pages listed in Technical Details (and in the Knowledge Curator's knowledge_problems report) "
            "to see whether frequently edited pages should be stabilized or split."
        ),
        source=SOURCE,
        details="\n".join(lines)[:2000],
    )


def exports_import_size_finding(*, sizes: ExportsImportSizes, since: datetime) -> StatusFindingV1:
    """WARNING finding when ``exports/`` + ``import/`` combined reach 5 GB (never auto-deletes)."""

    return StatusFindingV1(
        finding_id=f"{GROWTH_FINDING_PREFIX}exports_import_size:{since.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}",
        severity=StatusSeverity.WARNING,
        title=f"Team transfer archive folders (exports/ and import/) passed {readable_bytes(EXPORTS_IMPORT_THRESHOLD_BYTES)}",
        summary=(
            f"The exports/ and import/ folders together hold {readable_bytes(sizes.total)} "
            f"(exports/: {readable_bytes(sizes.exports_bytes)}, import/: {readable_bytes(sizes.import_bytes)}). "
            "Universal Agents never deletes finished export or import archive files automatically."
        ),
        action=(
            "Review the archive files in exports/ and import/ under the instance root and manually delete any "
            "finished backups you have copied elsewhere and no longer need."
        ),
        source=SOURCE,
        since=since,
        details=(
            f"exports/: {readable_bytes(sizes.exports_bytes)}\n"
            f"import/: {readable_bytes(sizes.import_bytes)}\n"
            f"Combined: {readable_bytes(sizes.total)}"
        ),
    )


def sqlite_free_pages_finding(
    *, target: DatabaseGrowthTarget, stats: SqliteFreePageStats, since: datetime
) -> StatusFindingV1:
    """WARNING finding when a SQLite DB is still in ``auto_vacuum=NONE`` with >30% free pages and >10 MB."""

    pct = stats.free_ratio * 100.0
    return StatusFindingV1(
        finding_id=f"{GROWTH_FINDING_PREFIX}sqlite_free_pages:{target.key}:{since.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}",
        severity=StatusSeverity.WARNING,
        title=f"{target.label} has {pct:.0f}% unused free pages (auto_vacuum=NONE)",
        summary=(
            f"{target.label} is {readable_bytes(stats.file_bytes)} on disk with {pct:.1f}% free pages "
            f"(about {readable_bytes(stats.reclaimable_bytes)} reclaimable) while SQLite auto_vacuum is still NONE "
            "(for example because startup migration was skipped when free disk headroom was tight)."
        ),
        action=(
            "Ensure free disk space is at least twice the database size plus 50 MB, stop the instance, and run "
            "`assistant_cli.py storage compact` to switch to auto_vacuum=INCREMENTAL and reclaim unused space."
        ),
        source=SOURCE,
        since=since,
        details=(
            f"Database: {target.label} ({target.location})\n"
            f"File size: {readable_bytes(stats.file_bytes)}\n"
            f"auto_vacuum: NONE (0)\n"
            f"Pages: {stats.freelist_count:,} free of {stats.page_count:,} ({pct:.1f}%, "
            f"~{readable_bytes(stats.reclaimable_bytes)} reclaimable)"
        )[:2000],
    )


def build_storage_growth(
    config: Any,
    stores_fn: Callable[[], list[tuple[str, StorageSettings]]],
    *,
    expensive_scan_ttl_seconds: float = DEFAULT_EXPENSIVE_SCAN_TTL_SECONDS,
) -> StorageGrowth:
    """Build the gateway's ``StorageGrowth`` evaluator from ``GatewayInstanceConfig``."""

    team_id = config.manager.team_id
    layout = config.layout

    def kb_stats() -> KnowledgeBaseStats:
        try:
            storage_settings = config.manager_storage_settings
        except ValueError as exc:
            logger.info(
                "Knowledge base growth check skipped because manager storage is not configured. "
                "event=storage_growth_kb_skipped error=%s",
                exc,
            )
            return KnowledgeBaseStats(page_count=0, text_bytes=0, high_revision_pages=(), high_revision_count=0)
        return measure_knowledge_base_stats(team_id, storage_settings)

    return StorageGrowth(
        database_targets=lambda: discover_database_growth_targets(stores_fn()),
        knowledge_stats=kb_stats,
        exports_import=lambda: measure_exports_and_import_sizes(layout),
        expensive_scan_ttl_seconds=expensive_scan_ttl_seconds,
    )


__all__ = [
    "DATABASE_SIZE_THRESHOLD_BYTES",
    "DEFAULT_EXPENSIVE_SCAN_TTL_SECONDS",
    "EXPORTS_IMPORT_THRESHOLD_BYTES",
    "GROWTH_FINDING_PREFIX",
    "HIGH_REVISION_FINDING_ID",
    "KB_PAGE_COUNT_THRESHOLD",
    "KB_TEXT_BYTES_THRESHOLD",
    "SQLITE_BLOAT_MIN_BYTES",
    "SQLITE_FREE_PAGE_PERCENT_THRESHOLD",
    "SQLITE_FREE_PAGE_RATIO_THRESHOLD",
    "STORAGE_GROWTH_SOURCE",
    "TOP_TABLES_LIMIT",
    "DatabaseGrowthTarget",
    "ExportsImportSizes",
    "LevelsTracker",
    "SqliteFreePageStats",
    "StorageGrowth",
    "TableSizeReport",
    "build_storage_growth",
    "database_size_finding",
    "discover_database_growth_targets",
    "exports_import_size_finding",
    "high_revision_pages_finding",
    "inspect_sqlite_free_pages",
    "is_lower_db_size_tier_of_previous",
    "knowledge_base_size_finding",
    "measure_exports_and_import_sizes",
    "measure_knowledge_base_stats",
    "postgres_top_tables",
    "sqlite_free_pages_finding",
    "sqlite_top_tables",
]
