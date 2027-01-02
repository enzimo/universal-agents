"""The one way this project reads YAML: PyYAML's safe loader, backed by the libyaml C library.

PyYAML ships two safe loaders. ``yaml.safe_load`` always picks the one written
in Python, which takes about ten times as long: a full ``instance_config.yaml``
costs tens of milliseconds, and running processes read it on their event loop.
Both build the same plain values with the same constructors.

Every runtime module reads YAML here, so one file never means two things in two
processes: the two loaders accept slightly different text (the C one also takes
a tab after a colon and an unquoted URL inside ``[...]``). There is no Python
fallback for the same reason. PyYAML's wheels for every supported platform
include the C loader, so an install without it is broken and fails on import.

Writing is not affected: ``yaml.safe_dump`` stays, because plan digests and
saved files depend on its exact output.
"""

from __future__ import annotations

from typing import IO, Any

import yaml

try:
    from yaml import CSafeLoader as SafeYamlLoader
except ImportError as exc:
    raise ImportError(
        "PyYAML was installed without its C loader. Reinstall it from a wheel: "
        "pip install --force-reinstall --only-binary PyYAML PyYAML"
    ) from exc


def load_yaml(source: str | bytes | IO[str] | IO[bytes], *, loader: type[SafeYamlLoader] = SafeYamlLoader) -> Any:
    """Read one YAML document into plain values; raise ``yaml.YAMLError`` when it is not valid.

    ``loader`` is for a ``SafeYamlLoader`` subclass with a stricter rule, such
    as refusing repeated keys.
    """

    try:
        return yaml.load(source, Loader=loader)  # noqa: S506 - always a safe loader
    except UnicodeEncodeError as exc:
        # Text holding half of a surrogate pair (possible in JSON requests)
        # cannot be handed to libyaml. Callers handle broken YAML, not this.
        raise yaml.YAMLError("the text contains characters that are not valid Unicode") from exc


__all__ = ["SafeYamlLoader", "load_yaml"]
