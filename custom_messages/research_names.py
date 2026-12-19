"""Pure naming and validation helpers for research artifact folders."""

from __future__ import annotations

import hashlib
import re

from id_generation import RANDOM_ID_SUFFIX_LENGTH, new_id_suffix

NO_ACTIVE_TASK = "no_active_task"
SLUG_MAX_LEN = 48
# Every task id's folder name: a readable start, "-", then this many hex
# characters of the id's SHA-256, within SLUG_MAX_LEN in total.
TASK_FOLDER_DIGEST_LEN = 12
TASK_FOLDER_READABLE_LEN = SLUG_MAX_LEN - 1 - TASK_FOLDER_DIGEST_LEN
_RESULT_FOLDER_NAME = re.compile(
    rf"\d{{8}}T\d{{6}}(?:\d{{6}})?Z_[a-z0-9._-]+_[0-9a-f]{{{RANDOM_ID_SUFFIX_LENGTH}}}"
)


def safe_slug(value: str, *, fallback: str = "artifact", max_len: int = SLUG_MAX_LEN) -> str:
    """A file-name-safe, lowercase slug."""

    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(value or "").strip().lower()).strip("-._")
    return (slug or fallback)[:max_len]


def task_folder_name(task_id: str) -> str:
    """A stable, readable folder name, at most 48 characters, for a task id.

    Every id gets up to 35 slug characters, "-" and 12 hex characters of its
    SHA-256. The digest distinguishes ids shortened or changed by slugging.
    Hashing safe ids too prevents one from matching another id's generated
    folder name, such as ``Report-A`` and ``report-a-a4ff557d33e9``.
    """

    readable = safe_slug(task_id, max_len=TASK_FOLDER_READABLE_LEN).rstrip("-._")
    # surrogatepass: an id decoded from JSON may hold a lone surrogate.
    digest = hashlib.sha256(task_id.encode("utf-8", errors="surrogatepass")).hexdigest()
    return f"{readable}-{digest[:TASK_FOLDER_DIGEST_LEN]}"


def result_folder_name(stamp: str, *labels: str) -> str:
    """A new folder name for one tool call's files: ``<stamp>_<labels>_<12 random hex>``.

    The stamp and labels (service, operation, query) keep it readable and in
    time order. The random ending keeps two calls in one task apart when the
    rest matches: parallel calls in one turn, the same query with another
    offset or page, or queries that differ only in case, punctuation or after
    their first 48 characters. Without it the second call reused the first
    call's folder and replaced its files, so the first call's returned paths
    showed the second call's results.
    """

    return "_".join([stamp, *(safe_slug(label) for label in labels), new_id_suffix()])


def is_result_folder_name(name: str) -> bool:
    """Whether a folder has the full generated name, including its random ending.

    Retention must not treat a person's dated notes as disposable tool output.
    The caller separately checks that the timestamp is a usable date.
    """

    return _RESULT_FOLDER_NAME.fullmatch(name) is not None


__all__ = [
    "NO_ACTIVE_TASK",
    "SLUG_MAX_LEN",
    "TASK_FOLDER_DIGEST_LEN",
    "TASK_FOLDER_READABLE_LEN",
    "is_result_folder_name",
    "result_folder_name",
    "safe_slug",
    "task_folder_name",
]
