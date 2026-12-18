"""Pure DP5 tool-family argument normalization and input-validation rules (P20).

Split out of the former ``custom_tools.call_arg_rules`` monolith into seven cohesive
tool-family modules so both pre-tool access checks (``custom_agents.call_access_checks``)
and tool implementations (``custom_tools``) import downward from ``access_control``
without cross-layer cycles or PortSlots:

- ``common``: shared boolean and JSON string-list parsers
- ``shell``: shell command normalization, credential CLI blocks, loopback/path-token checks
- ``python_env``: Python environment slug, package/arg normalization, and command rules
- ``web_research``: Exa, Brave, and Crawl4AI screenshot reachability and URL constants
- ``knowledge_aar``: AfterActionReport review status, ``KnowledgeLesson``, and site-kind rules
- ``tool_setup``: ``set_up_tools`` tool-id and level parsing rules
- ``ssh_sudo``: brokered SSH sudo command/flag normalization and argument validation
"""
