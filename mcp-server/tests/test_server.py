"""Protocol + tool tests. Run from project root:

    python3 -m unittest discover -s tests -v
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mcp_server.server import MCPServer  # noqa: E402


def rpc(server, method, params=None, msg_id=1):
    return server.handle_message(
        {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}}
    )


def call_tool(server, name, arguments):
    response = rpc(server, "tools/call", {"name": name, "arguments": arguments})
    assert "result" in response, response
    return response["result"]


class HandshakeTests(unittest.TestCase):
    def setUp(self):
        self.server = MCPServer()

    def test_initialize_negotiates_known_version(self):
        response = rpc(self.server, "initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        })
        result = response["result"]
        self.assertEqual(result["protocolVersion"], "2024-11-05")
        self.assertEqual(result["serverInfo"]["name"], "vignesh-mcp-server")
        for capability in ("tools", "resources", "prompts"):
            self.assertIn(capability, result["capabilities"])

    def test_initialize_offers_latest_for_unknown_version(self):
        response = rpc(self.server, "initialize", {"protocolVersion": "1999-01-01"})
        self.assertEqual(response["result"]["protocolVersion"], "2025-03-26")

    def test_initialized_notification_gets_no_reply(self):
        reply = self.server.handle_message(
            {"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertIsNone(reply)

    def test_ping(self):
        self.assertEqual(rpc(self.server, "ping")["result"], {})


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        workspace = Path(self.tmp.name)
        (workspace / "hello.txt").write_text("MCP makes tools composable.\nSecond line.\n")
        (workspace / "sub").mkdir()
        (workspace / "sub" / "data.md").write_text("# Data\nNothing about protocols here.\n")
        self.server = MCPServer(workspace=workspace)

    def tearDown(self):
        self.tmp.cleanup()

    def test_tools_list(self):
        tools = rpc(self.server, "tools/list")["result"]["tools"]
        names = {tool["name"] for tool in tools}
        self.assertEqual(names, {"calculator", "summarize_text", "search_files",
                                 "current_time", "convert_units"})
        for tool in tools:
            self.assertEqual(tool["inputSchema"]["type"], "object")
            self.assertTrue(tool["description"])

    def test_calculator(self):
        result = call_tool(self.server, "calculator", {"expression": "(3 + 4) * sqrt(16)"})
        self.assertFalse(result["isError"])
        self.assertIn("= 28", result["content"][0]["text"])

    def test_calculator_rejects_code(self):
        result = call_tool(self.server, "calculator",
                           {"expression": "__import__('os').system('echo hi')"})
        self.assertTrue(result["isError"])

    def test_calculator_division_by_zero_is_tool_error(self):
        result = call_tool(self.server, "calculator", {"expression": "1/0"})
        self.assertTrue(result["isError"])
        self.assertIn("zero", result["content"][0]["text"])

    def test_summarize_text(self):
        text = (
            "Cats are small domesticated mammals. Cats sleep for long hours every day. "
            "Dogs are loyal domesticated animals. Cats groom themselves frequently. "
            "Birds can fly using wings."
        )
        result = call_tool(self.server, "summarize_text",
                           {"text": text, "max_sentences": 2})
        summary = result["content"][0]["text"]
        self.assertFalse(result["isError"])
        self.assertLess(len(summary), len(text))
        self.assertIn("Cats", summary)

    def test_search_files_content_and_filename(self):
        result = call_tool(self.server, "search_files", {"query": "composable"})
        self.assertIn("hello.txt:1", result["content"][0]["text"])
        result = call_tool(self.server, "search_files", {"query": "data.md"})
        self.assertIn("filename match", result["content"][0]["text"])
        result = call_tool(self.server, "search_files", {"query": "nonexistent-xyz"})
        self.assertIn("No matches", result["content"][0]["text"])

    def test_current_time(self):
        result = call_tool(self.server, "current_time", {"timezone": "Asia/Kolkata"})
        self.assertRegex(result["content"][0]["text"], r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
        result = call_tool(self.server, "current_time", {"timezone": "Not/AZone"})
        self.assertTrue(result["isError"])

    def test_convert_units(self):
        result = call_tool(self.server, "convert_units",
                           {"value": 100, "from_unit": "km", "to_unit": "mi"})
        self.assertIn("62.1371", result["content"][0]["text"])
        result = call_tool(self.server, "convert_units",
                           {"value": 100, "from_unit": "c", "to_unit": "f"})
        self.assertIn("212", result["content"][0]["text"])
        result = call_tool(self.server, "convert_units",
                           {"value": 1, "from_unit": "km", "to_unit": "kg"})
        self.assertTrue(result["isError"])


class ResourceAndPromptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        workspace = Path(self.tmp.name)
        (workspace / "notes.txt").write_text("hello resources\n")
        self.server = MCPServer(workspace=workspace)

    def tearDown(self):
        self.tmp.cleanup()

    def test_resources_list_and_read(self):
        resources = rpc(self.server, "resources/list")["result"]["resources"]
        uris = {r["uri"] for r in resources}
        self.assertIn("info://server", uris)
        self.assertIn("workspace:///notes.txt", uris)

        read = rpc(self.server, "resources/read", {"uri": "workspace:///notes.txt"})
        self.assertEqual(read["result"]["contents"][0]["text"], "hello resources\n")

        info = rpc(self.server, "resources/read", {"uri": "info://server"})
        self.assertIn("calculator", info["result"]["contents"][0]["text"])

    def test_resource_path_traversal_blocked(self):
        response = rpc(self.server, "resources/read",
                       {"uri": "workspace:///../secret.txt"})
        self.assertIn("error", response)
        self.assertEqual(response["error"]["code"], -32602)

    def test_prompts_list_and_get(self):
        prompts = rpc(self.server, "prompts/list")["result"]["prompts"]
        self.assertEqual({p["name"] for p in prompts},
                         {"summarize", "code_review", "explain_concept"})

        got = rpc(self.server, "prompts/get", {
            "name": "explain_concept",
            "arguments": {"concept": "embeddings", "level": "beginner"},
        })
        message = got["result"]["messages"][0]
        self.assertEqual(message["role"], "user")
        self.assertIn("embeddings", message["content"]["text"])

    def test_prompt_missing_required_argument(self):
        response = rpc(self.server, "prompts/get",
                       {"name": "summarize", "arguments": {}})
        self.assertEqual(response["error"]["code"], -32602)


class ErrorHandlingTests(unittest.TestCase):
    def setUp(self):
        self.server = MCPServer()

    def test_parse_error(self):
        response = self.server.handle_line("{not json")
        self.assertEqual(response["error"]["code"], -32700)
        self.assertIsNone(response["id"])

    def test_invalid_request(self):
        response = self.server.handle_message({"method": "ping", "id": 1})
        self.assertEqual(response["error"]["code"], -32600)

    def test_method_not_found(self):
        response = rpc(self.server, "no/such/method")
        self.assertEqual(response["error"]["code"], -32601)

    def test_unknown_tool_is_invalid_params(self):
        response = rpc(self.server, "tools/call", {"name": "nope", "arguments": {}})
        self.assertEqual(response["error"]["code"], -32602)
        self.assertIn("calculator", response["error"]["data"]["available"])

    def test_missing_tool_name(self):
        response = rpc(self.server, "tools/call", {"arguments": {}})
        self.assertEqual(response["error"]["code"], -32602)

    def test_unknown_notification_ignored(self):
        reply = self.server.handle_message(
            {"jsonrpc": "2.0", "method": "notifications/whatever"})
        self.assertIsNone(reply)


class StdioTransportTests(unittest.TestCase):
    def test_server_over_real_stdio(self):
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=str(root / "src"))
        proc = subprocess.Popen(
            [sys.executable, "-m", "mcp_server"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
        )
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                        "clientInfo": {"name": "test", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "calculator", "arguments": {"expression": "6*7"}}},
        ]
        stdout, _ = proc.communicate(
            "".join(json.dumps(r) + "\n" for r in requests), timeout=15)
        self.assertEqual(proc.returncode, 0)
        replies = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in replies], [1, 2])  # notification: no reply
        self.assertIn("42", replies[1]["result"]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
