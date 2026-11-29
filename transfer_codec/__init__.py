"""Zero-runtime-host leaf codec for Universal Agents team transfer archives and export requests.

This package owns the wire format, archive reader/writer, cryptography, atomic
private JSON helpers, section summary catalog, version-upgrade dispatch,
``/upgrade`` export-request contracts, and the unfinished-import startup guard.

It depends only on the Python standard library, Pydantic, PyNaCl, and
``size_presentation``. It never imports ``team_transfer``,
``secure_tool_broker``, ``assistant_gateway``, ``custom_agents``,
``custom_tools``, ``storage``, ``model_providers``, or ``strands``.
"""
