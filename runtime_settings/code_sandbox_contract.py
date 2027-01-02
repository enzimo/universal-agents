"""Shared names for the agent code-execution sandbox setting.

``security_layer.code_execution`` is validated in ``runtime_settings.security``
and enforced in ``custom_tools.code_sandbox``. The launcher passes the
resolved values to runtime processes through the environment variables below.
Keeping the names here lets configuration, launch, and enforcement agree
without the settings layer importing tool code.
"""

CODE_SANDBOX_REQUIRED = "required"
CODE_SANDBOX_OFF = "off"
CODE_SANDBOX_MODES = (CODE_SANDBOX_REQUIRED, CODE_SANDBOX_OFF)

ENV_CODE_SANDBOX_MODE = "CODE_SANDBOX_MODE"
ENV_CODE_SANDBOX_EXTRA_READ_PATHS = "CODE_SANDBOX_EXTRA_READ_PATHS"
ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS = "CODE_SANDBOX_EXTRA_WRITE_PATHS"

REASON_CODE_SANDBOX_UNAVAILABLE = "code_sandbox_unavailable"


class CodeSandboxUnavailable(RuntimeError):
    """The sandbox is required but cannot be applied on this system."""

    reason_code = REASON_CODE_SANDBOX_UNAVAILABLE

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = bool(transient)
