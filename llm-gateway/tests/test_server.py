import json
import threading
import unittest
import urllib.error
import urllib.request

from llm_gateway.config import ApiKey, GatewayConfig, RouteTarget
from llm_gateway.gateway import Gateway
from llm_gateway.providers import MockProvider
from llm_gateway.server import make_server
from llm_gateway.store import UsageStore


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = GatewayConfig(
            api_keys={"sk-test": ApiKey("test", "sk-test", budget_usd=1.0, rpm=60)},
            routes={"fast": [RouteTarget("mock", "mock-fast")]},
            providers={"mock": MockProvider()},
        )
        cls.server = make_server(Gateway(config, store=UsageStore()), "127.0.0.1", 0)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def call(self, path, key=None, payload=None, raw=None):
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        data = raw if raw is not None else (
            json.dumps(payload).encode() if payload is not None else None)
        req = urllib.request.Request(self.base + path, data=data, headers=headers,
                                     method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, dict(resp.headers), json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers), json.loads(exc.read().decode())

    def test_health_no_auth(self):
        status, _, body = self.call("/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertIn("fast", body["routes"])

    def test_chat_round_trip_and_headers(self):
        status, headers, body = self.call(
            "/v1/chat/completions", key="sk-test",
            payload={"model": "fast",
                     "messages": [{"role": "user", "content": "ping"}]})
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("X-Gateway-Provider"), "mock")
        self.assertIn("ping", body["choices"][0]["message"]["content"])

    def test_usage_requires_auth(self):
        status, _, body = self.call("/v1/usage")
        self.assertEqual(status, 401)
        status, _, body = self.call("/v1/usage", key="sk-test")
        self.assertEqual(status, 200)
        self.assertEqual(body["api_key_id"], "test")

    def test_invalid_json_and_unknown_route(self):
        status, _, body = self.call("/v1/chat/completions", key="sk-test", raw=b"{nope")
        self.assertEqual((status, body["error"]["code"]), (400, "invalid_json"))
        status, _, body = self.call("/v1/nope", key="sk-test")
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
