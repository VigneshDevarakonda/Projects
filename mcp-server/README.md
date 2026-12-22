# MCP Server — Model Context Protocol from Scratch

A working [Model Context Protocol](https://modelcontextprotocol.io) server implemented
from scratch in **pure Python standard library** — no SDK, no dependencies. It speaks
JSON-RPC 2.0 over stdio, exactly like production MCP servers, and can be plugged into
Claude Desktop, Cursor, or any MCP-compatible client.

## Why build it from scratch?

MCP is the standard that lets AI applications (hosts like Claude Desktop or Cursor)
connect to external capabilities through one protocol instead of custom glue code per
integration. An MCP **server** exposes three kinds of primitives:

| Primitive | What it is | Controlled by |
|---|---|---|
| **Tools** | Functions the model can call (calculator, search, …) | Model |
| **Resources** | Data the client can read into context (files, info) | Application |
| **Prompts** | Reusable prompt templates with arguments | User |

Building the protocol by hand shows there is no magic: it is newline-delimited
JSON-RPC 2.0 messages over the server process's stdin/stdout.

## How the protocol works here

```
Client (Claude Desktop / Cursor / demo)          This server
        │                                              │
        │── {"method":"initialize", ...} ─────────────▶│  handshake: negotiate
        │◀─ {"result":{"protocolVersion":...,        │  protocol version +
        │      "capabilities":{...}, "serverInfo":..}} │  declare capabilities
        │── {"method":"notifications/initialized"} ───▶│  (notification: no reply)
        │── {"method":"tools/list"} ──────────────────▶│
        │◀─ {"result":{"tools":[{name, description,   │
        │      inputSchema}, ...]}}                    │
        │── {"method":"tools/call", "params":         │
        │      {"name":"calculator",                  │
        │       "arguments":{"expression":"6*7"}}} ──▶│
        │◀─ {"result":{"content":[{"type":"text",     │
        │      "text":"6*7 = 42"}], "isError":false}}  │
```

Key details implemented:

- **Version negotiation** — the client proposes a `protocolVersion`; the server echoes
  it if supported (`2025-03-26`, `2024-11-05`), otherwise offers its latest.
- **Requests vs notifications** — messages with an `id` get a response; notifications
  (no `id`, e.g. `notifications/initialized`) never do.
- **Two kinds of errors** — protocol problems are JSON-RPC errors
  (`-32700` parse, `-32600` invalid request, `-32601` method not found,
  `-32602` invalid params, `-32603` internal). Tool *execution* failures
  (e.g. division by zero) return a normal result with `"isError": true`, so the
  model can read the error and retry — this distinction is a core MCP design point.
- **Clean stdout** — protocol messages only; any logging goes to stderr.

## Tools

| Tool | Description |
|---|---|
| `calculator` | Safe arithmetic via AST walking (no `eval`): `+ - * / // % **`, `pi/e/tau`, `sqrt/abs/round/min/max/sin/cos/tan/log/exp/floor/ceil` |
| `summarize_text` | Extractive summary — word-frequency sentence scoring, no LLM needed |
| `search_files` | Filename + content search inside a sandboxed workspace directory |
| `current_time` | Current time in `UTC`, `local`, or any IANA timezone (`Asia/Kolkata`, …) |
| `convert_units` | Length, mass, volume, speed, data, time, and temperature (`c/f/k`) |

**Resources:** `info://server` plus every file in the workspace as
`workspace:///<path>` (path-traversal protected).
**Prompts:** `summarize`, `code_review`, `explain_concept`.

## Quick start

```bash
# Run the client demo (spawns the server and calls everything)
python3 examples/client_demo.py

# Run the tests (23 tests: handshake, tools, resources, prompts, errors, real stdio)
python3 -m unittest discover -s tests -v

# Run the server itself (waits for JSON-RPC on stdin)
PYTHONPATH=src python3 -m mcp_server
# optionally point file search/resources at another folder:
PYTHONPATH=src python3 -m mcp_server --workspace /path/to/folder
# or set MCP_WORKSPACE=/path/to/folder
```

Requires Python 3.10+. Zero dependencies.

## Connect it to Claude Desktop

Add this to `claude_desktop_config.json`
(macOS: `~/Library/Application Support/Claude/`, Windows: `%APPDATA%\Claude\`),
adjusting the path to where you cloned this project, then restart Claude Desktop:

```json
{
  "mcpServers": {
    "vignesh-mcp-server": {
      "command": "python3",
      "args": ["-m", "mcp_server", "--workspace", "/absolute/path/to/mcp-server/workspace"],
      "env": {
        "PYTHONPATH": "/absolute/path/to/mcp-server/src"
      }
    }
  }
}
```

## Connect it to Cursor

Add the same block to `.cursor/mcp.json` in your project (or Cursor Settings → MCP):

```json
{
  "mcpServers": {
    "vignesh-mcp-server": {
      "command": "python3",
      "args": ["-m", "mcp_server", "--workspace", "/absolute/path/to/mcp-server/workspace"],
      "env": {
        "PYTHONPATH": "/absolute/path/to/mcp-server/src"
      }
    }
  }
}
```

Then ask the model something like *"Use the calculator to work out (3+4)*sqrt(16)"*
or *"Search my workspace files for 'protocol'"*.

## Project layout

```
mcp-server/
├── src/mcp_server/
│   ├── server.py     # JSON-RPC 2.0 + MCP method handlers (transport-independent core)
│   ├── tools.py      # the five tool implementations + registry with JSON Schemas
│   └── __main__.py   # python -m mcp_server
├── examples/
│   └── client_demo.py  # minimal MCP client: spawns server, calls tools/resources/prompts
├── tests/
│   └── test_server.py  # 23 unittest tests, incl. a real subprocess stdio test
├── workspace/          # sample files exposed via search_files + resources
└── pyproject.toml
```

The server core (`MCPServer.handle_message`) is transport-independent, so the full
protocol is unit-testable without spawning a process — the stdio loop in `serve()`
is a thin wrapper around it.

## Design notes

- **Sandboxing:** `search_files` and `workspace://` resources resolve paths and reject
  anything escaping the workspace directory; symlinks are skipped; files over 1 MB or
  non-UTF-8 are skipped during search.
- **No `eval`:** the calculator walks the parsed AST and only allows numeric literals,
  arithmetic operators, named constants, and a whitelist of math functions.
- **Never crash the transport:** unexpected handler exceptions become `-32603`
  responses; one bad message cannot kill the server.

## What I learned

MCP's power is standardization, not complexity: a handshake, capability declaration,
and three list/call method pairs are enough for any compliant client to discover and
use your tools. The subtlest part is error semantics — protocol errors vs tool errors
with `isError` — because that decides whether the model can self-correct or the whole
call just fails.
