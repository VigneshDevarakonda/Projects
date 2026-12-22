"""A Model Context Protocol (MCP) server built from scratch.

Transport: newline-delimited JSON-RPC 2.0 over stdio — the standard MCP
stdio transport. One JSON object per line in each direction. Logs, if any,
must go to stderr so stdout stays a clean protocol channel.

Implemented methods
-------------------
- ``initialize``            handshake + capability negotiation
- ``notifications/initialized``  (notification, no reply)
- ``ping``
- ``tools/list`` / ``tools/call``
- ``resources/list`` / ``resources/read``
- ``prompts/list`` / ``prompts/get``

Error handling follows JSON-RPC 2.0: parse errors (-32700), invalid
requests (-32600), unknown methods (-32601), invalid params (-32602),
internal errors (-32603). Tool *execution* failures are returned as
normal results with ``isError: true``, as the MCP spec requires.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import unquote, urlparse

from .tools import TOOLS, default_workspace

SERVER_NAME = "vignesh-mcp-server"
SERVER_VERSION = "1.0.0"
# Protocol revisions this server understands, newest first.
SUPPORTED_PROTOCOLS = ["2025-03-26", "2024-11-05"]
LATEST_PROTOCOL = SUPPORTED_PROTOCOLS[0]

# JSON-RPC 2.0 error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


PROMPTS: dict[str, dict] = {
    "summarize": {
        "description": "Summarize a piece of text in a chosen style.",
        "arguments": [
            {"name": "text", "description": "Text to summarize", "required": True},
            {"name": "style", "description": "e.g. bullet points, one paragraph, ELI5", "required": False},
        ],
        "template": "Summarize the following text{style_clause}:\n\n{text}",
    },
    "code_review": {
        "description": "Review a code snippet for bugs, clarity, and performance.",
        "arguments": [
            {"name": "code", "description": "The code to review", "required": True},
            {"name": "language", "description": "Programming language", "required": False},
        ],
        "template": (
            "Review this {language} code. Point out bugs first, then clarity and "
            "performance issues, and end with a short improved version:\n\n```{language}\n{code}\n```"
        ),
    },
    "explain_concept": {
        "description": "Explain a concept at a chosen level, with an example.",
        "arguments": [
            {"name": "concept", "description": "Concept to explain", "required": True},
            {"name": "level", "description": "beginner, intermediate, or expert", "required": False},
        ],
        "template": (
            "Explain {concept} for a {level} audience. Start with a one-line intuition, "
            "then the key mechanics, then one concrete example."
        ),
    },
}


class MCPServer:
    """Transport-independent MCP server core.

    ``handle_message`` takes one decoded JSON-RPC message and returns the
    response dict, or ``None`` for notifications. Keeping it pure makes
    the whole protocol unit-testable without spawning a process.
    """

    def __init__(self, workspace: Path | None = None):
        self.workspace = (workspace or default_workspace()).resolve()
        self.initialized = False
        self.client_info: dict = {}

    # -- JSON-RPC plumbing -------------------------------------------------

    def handle_line(self, line: str) -> dict | None:
        """Handle one raw line from stdin; returns a response or None."""
        line = line.strip()
        if not line:
            return None
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            return self._error(None, PARSE_ERROR, f"Parse error: {exc.msg}")
        if isinstance(message, list):  # JSON-RPC batch (not used by MCP, but cheap to support)
            responses = [r for r in (self.handle_message(m) for m in message) if r is not None]
            return responses or None  # type: ignore[return-value]
        return self.handle_message(message)

    def handle_message(self, message: Any) -> dict | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return self._error(None, INVALID_REQUEST, "Invalid Request: expected JSON-RPC 2.0 object")

        method = message.get("method")
        msg_id = message.get("id")
        is_notification = "id" not in message

        if not isinstance(method, str):
            if is_notification:
                return None
            return self._error(msg_id, INVALID_REQUEST, "Invalid Request: 'method' must be a string")

        params = message.get("params") or {}
        if not isinstance(params, dict):
            if is_notification:
                return None
            return self._error(msg_id, INVALID_PARAMS, "Invalid params: expected an object")

        handler = self._handlers().get(method)
        if handler is None:
            if is_notification:
                return None  # unknown notifications are ignored
            return self._error(msg_id, METHOD_NOT_FOUND, f"Method not found: {method}")

        try:
            result = handler(params)
        except RpcError as exc:
            if is_notification:
                return None
            return self._error(msg_id, exc.code, exc.message, exc.data)
        except Exception as exc:  # never crash the transport on one bad call
            if is_notification:
                return None
            return self._error(msg_id, INTERNAL_ERROR, f"Internal error: {exc}")

        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    @staticmethod
    def _error(msg_id: Any, code: int, message: str, data: Any = None) -> dict:
        error: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        return {"jsonrpc": "2.0", "id": msg_id, "error": error}

    def _handlers(self) -> dict:
        return {
            "initialize": self._initialize,
            "notifications/initialized": lambda params: None,
            "notifications/cancelled": lambda params: None,
            "ping": lambda params: {},
            "tools/list": self._tools_list,
            "tools/call": self._tools_call,
            "resources/list": self._resources_list,
            "resources/read": self._resources_read,
            "prompts/list": self._prompts_list,
            "prompts/get": self._prompts_get,
        }

    # -- lifecycle -----------------------------------------------------------

    def _initialize(self, params: dict) -> dict:
        requested = params.get("protocolVersion")
        # Negotiate: echo the client's version if we speak it, else offer ours.
        negotiated = requested if requested in SUPPORTED_PROTOCOLS else LATEST_PROTOCOL
        self.client_info = params.get("clientInfo") or {}
        self.initialized = True
        return {
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
                "prompts": {"listChanged": False},
            },
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": (
                "Utility MCP server: calculator, extractive summarizer, workspace "
                "file search, current time, and unit conversion, plus workspace "
                "files as resources and a few reusable prompts."
            ),
        }

    # -- tools ---------------------------------------------------------------

    def _tools_list(self, params: dict) -> dict:
        return {
            "tools": [
                {
                    "name": name,
                    "description": spec["description"],
                    "inputSchema": spec["inputSchema"],
                }
                for name, spec in TOOLS.items()
            ]
        }

    def _tools_call(self, params: dict) -> dict:
        name = params.get("name")
        if not isinstance(name, str):
            raise RpcError(INVALID_PARAMS, "Invalid params: 'name' (string) is required")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise RpcError(INVALID_PARAMS, "Invalid params: 'arguments' must be an object")
        spec = TOOLS.get(name)
        if spec is None:
            raise RpcError(INVALID_PARAMS, f"Unknown tool: {name}",
                           {"available": sorted(TOOLS)})
        try:
            if name == "search_files":
                text = spec["fn"](arguments, workspace=self.workspace)
            else:
                text = spec["fn"](arguments)
        except ValueError as exc:
            # Tool execution error -> result with isError, not a protocol error.
            return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
        return {"content": [{"type": "text", "text": text}], "isError": False}

    # -- resources -------------------------------------------------------------

    def _resource_entries(self) -> list[dict]:
        entries = [
            {
                "uri": "info://server",
                "name": "Server info",
                "description": "Name, version, protocol, and available tools of this MCP server.",
                "mimeType": "text/plain",
            }
        ]
        if self.workspace.is_dir():
            for path in sorted(self.workspace.rglob("*")):
                if path.is_file() and not path.is_symlink():
                    rel = path.relative_to(self.workspace).as_posix()
                    entries.append(
                        {
                            "uri": f"workspace:///{rel}",
                            "name": rel,
                            "description": f"Workspace file {rel}",
                            "mimeType": "text/plain",
                        }
                    )
        return entries

    def _resources_list(self, params: dict) -> dict:
        return {"resources": self._resource_entries()}

    def _resources_read(self, params: dict) -> dict:
        uri = params.get("uri")
        if not isinstance(uri, str):
            raise RpcError(INVALID_PARAMS, "Invalid params: 'uri' (string) is required")

        if uri == "info://server":
            text = (
                f"{SERVER_NAME} v{SERVER_VERSION}\n"
                f"Protocol: MCP {LATEST_PROTOCOL} over stdio (JSON-RPC 2.0)\n"
                f"Workspace: {self.workspace}\n"
                f"Tools: {', '.join(sorted(TOOLS))}\n"
                f"Prompts: {', '.join(sorted(PROMPTS))}\n"
            )
            return {"contents": [{"uri": uri, "mimeType": "text/plain", "text": text}]}

        parsed = urlparse(uri)
        if parsed.scheme != "workspace":
            raise RpcError(INVALID_PARAMS, f"Unknown resource scheme: {uri}")
        rel = unquote(parsed.path).lstrip("/")
        target = (self.workspace / rel).resolve()
        # Sandbox: the resolved path must stay inside the workspace.
        if self.workspace not in target.parents and target != self.workspace:
            raise RpcError(INVALID_PARAMS, "Resource path escapes the workspace")
        if not target.is_file():
            raise RpcError(INVALID_PARAMS, f"Resource not found: {uri}")
        try:
            text = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise RpcError(INTERNAL_ERROR, f"Could not read resource: {exc}") from exc
        return {"contents": [{"uri": uri, "mimeType": "text/plain", "text": text}]}

    # -- prompts ---------------------------------------------------------------

    def _prompts_list(self, params: dict) -> dict:
        return {
            "prompts": [
                {
                    "name": name,
                    "description": spec["description"],
                    "arguments": spec["arguments"],
                }
                for name, spec in PROMPTS.items()
            ]
        }

    def _prompts_get(self, params: dict) -> dict:
        name = params.get("name")
        if not isinstance(name, str):
            raise RpcError(INVALID_PARAMS, "Invalid params: 'name' (string) is required")
        spec = PROMPTS.get(name)
        if spec is None:
            raise RpcError(INVALID_PARAMS, f"Unknown prompt: {name}",
                           {"available": sorted(PROMPTS)})
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise RpcError(INVALID_PARAMS, "Invalid params: 'arguments' must be an object")
        for arg in spec["arguments"]:
            if arg["required"] and not arguments.get(arg["name"]):
                raise RpcError(INVALID_PARAMS,
                               f"Missing required prompt argument: {arg['name']}")

        values = {arg["name"]: str(arguments.get(arg["name"], "")) for arg in spec["arguments"]}
        if name == "summarize":
            style = values.get("style", "")
            values["style_clause"] = f" as {style}" if style else ""
        if name == "code_review":
            values["language"] = values.get("language") or "python"
        if name == "explain_concept":
            values["level"] = values.get("level") or "beginner"

        text = spec["template"].format(**values)
        return {
            "description": spec["description"],
            "messages": [
                {"role": "user", "content": {"type": "text", "text": text}}
            ],
        }


def serve(stdin: TextIO | None = None, stdout: TextIO | None = None,
          workspace: Path | None = None) -> None:
    """Run the stdio transport loop until stdin closes."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    server = MCPServer(workspace=workspace)
    print(f"{SERVER_NAME} v{SERVER_VERSION} ready on stdio", file=sys.stderr)
    for line in stdin:
        response = server.handle_line(line)
        if response is not None:
            stdout.write(json.dumps(response) + "\n")
            stdout.flush()


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    workspace = None
    if argv[:1] == ["--workspace"] and len(argv) == 2:
        workspace = Path(argv[1]).expanduser()
    elif argv:
        print("usage: python -m mcp_server [--workspace DIR]", file=sys.stderr)
        raise SystemExit(2)
    serve(workspace=workspace)


if __name__ == "__main__":
    main()
