#!/usr/bin/env python3
"""Minimal MCP client demo.

Spawns the server as a subprocess and speaks newline-delimited JSON-RPC 2.0
to it over stdio — exactly what Claude Desktop, Cursor, or any MCP host
does under the hood.

Run from the project root:  python3 examples/client_demo.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class MCPClient:
    """Tiny synchronous MCP client over a subprocess's stdio."""

    def __init__(self, command: list[str], env: dict | None = None):
        self.proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        self._next_id = 0

    def _send(self, message: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict | None = None) -> dict:
        self._next_id += 1
        request_id = self._next_id
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method,
                    "params": params or {}})
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("server closed the connection")
            message = json.loads(line)
            if message.get("id") == request_id:
                if "error" in message:
                    raise RuntimeError(f"{method} failed: {message['error']}")
                return message["result"]
            # A real client would dispatch server notifications/requests here.

    def notify(self, method: str, params: dict | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def call_tool(self, name: str, arguments: dict) -> str:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        text = "".join(block.get("text", "") for block in result["content"])
        if result.get("isError"):
            raise RuntimeError(f"tool {name} error: {text}")
        return text

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=5)


def main() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    client = MCPClient([sys.executable, "-m", "mcp_server"], env=env)
    try:
        # 1. Handshake -----------------------------------------------------
        init = client.request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "client-demo", "version": "1.0.0"},
        })
        print(f"Connected to {init['serverInfo']['name']} v{init['serverInfo']['version']}"
              f" (protocol {init['protocolVersion']})")
        client.notify("notifications/initialized")

        # 2. Discover tools -------------------------------------------------
        tools = client.request("tools/list")["tools"]
        print("\nTools:", ", ".join(tool["name"] for tool in tools))

        # 3. Call every tool -------------------------------------------------
        print("\ncalculator:    ", client.call_tool(
            "calculator", {"expression": "(3 + 4) * sqrt(16) + 2**10"}))
        print("convert_units: ", client.call_tool(
            "convert_units", {"value": 100, "from_unit": "km", "to_unit": "mi"}))
        print("current_time:  ", client.call_tool(
            "current_time", {"timezone": "Asia/Kolkata"}))
        print("search_files:  ", client.call_tool(
            "search_files", {"query": "protocol"}).replace("\n", "\n                 "))
        article = (
            "The Model Context Protocol standardizes how AI applications connect to tools. "
            "Before MCP, every integration needed custom glue code for every model. "
            "MCP uses JSON-RPC so clients and servers can exchange structured messages. "
            "Servers expose tools, resources, and prompts that any compliant client can use. "
            "This makes AI tooling composable, reusable, and much easier to share."
        )
        print("summarize_text:", client.call_tool(
            "summarize_text", {"text": article, "max_sentences": 2}))

        # 4. Resources --------------------------------------------------------
        resources = client.request("resources/list")["resources"]
        print("\nResources:", ", ".join(r["uri"] for r in resources))
        info = client.request("resources/read", {"uri": "info://server"})
        print(info["contents"][0]["text"])

        # 5. Prompts ------------------------------------------------------------
        prompts = client.request("prompts/list")["prompts"]
        print("Prompts:", ", ".join(p["name"] for p in prompts))
        prompt = client.request("prompts/get", {
            "name": "explain_concept",
            "arguments": {"concept": "reward shaping", "level": "beginner"},
        })
        print("prompt text:", prompt["messages"][0]["content"]["text"])

        # 6. Error handling -------------------------------------------------------
        try:
            client.call_tool("calculator", {"expression": "1 / 0"})
        except RuntimeError as exc:
            print("\nExpected tool error handled:", exc)
    finally:
        client.close()
    print("\nDemo finished cleanly.")


if __name__ == "__main__":
    main()
