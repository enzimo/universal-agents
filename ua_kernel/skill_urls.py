"""Pure external skill repository URL validation shared across config and skill services."""

from __future__ import annotations

import re
from typing import Any, Final
from urllib.parse import urlparse

GITHUB_HOST: Final[str] = "github.com"
MAX_EXTERNAL_SKILL_REPOSITORIES: Final[int] = 12
_GITHUB_COMPONENT_RE = re.compile(r"[A-Za-z0-9_.-]+\Z")


def validate_github_repository_url(raw_url: str) -> str:
    """Return one canonical, public, credential-free GitHub clone URL."""

    rendered = str(raw_url or "").strip()
    parsed = urlparse(rendered)
    if parsed.scheme != "https" or (parsed.hostname or "").casefold() != GITHUB_HOST:
        raise ValueError("Skill repositories must use a public https://github.com URL.")
    if "@" in parsed.netloc or ":" in parsed.netloc:
        raise ValueError("Skill repository URLs must not contain credentials or a port.")
    if parsed.query or parsed.fragment or parsed.params:
        raise ValueError("Skill repository URLs must not contain query parameters or fragments.")
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) != 2 or any(part in {".", ".."} for part in parts):
        raise ValueError("Use a GitHub repository URL in the form https://github.com/owner/repo.")
    owner, repository = parts
    if repository.endswith(".git"):
        repository = repository[:-4]
    if (
        not owner
        or not repository
        or repository in {".", ".."}
        or not _GITHUB_COMPONENT_RE.fullmatch(owner)
        or not _GITHUB_COMPONENT_RE.fullmatch(repository)
    ):
        raise ValueError("GitHub owner and repository names contain unsupported characters.")
    return f"https://github.com/{owner}/{repository}.git"


def normalize_external_skill_repository_urls(raw_repositories: Any) -> list[str]:
    """Validate and deduplicate configured external GitHub skill repository URLs."""

    if raw_repositories is None:
        return []
    if not isinstance(raw_repositories, (list, tuple)):
        raise ValueError("External skill repositories must be a list of public GitHub URLs.")
    repositories: list[str] = []
    seen: set[str] = set()
    for raw_url in raw_repositories:
        rendered = str(raw_url or "").strip()
        if not rendered:
            continue
        url = validate_github_repository_url(rendered)
        if url in seen:
            continue
        seen.add(url)
        repositories.append(url)
        if len(repositories) > MAX_EXTERNAL_SKILL_REPOSITORIES:
            raise ValueError(
                f"At most {MAX_EXTERNAL_SKILL_REPOSITORIES} external skill repositories are supported."
            )
    return repositories
