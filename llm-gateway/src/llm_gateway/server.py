"""HTTP layer: stdlib ``http.server``, OpenAI-compatible surface.

    POST /v1/chat/completions   (Bearer gateway key)
    GET  /v1/usage              (Bearer gateway key)
    GET  /health                (no auth)
"""
from __future__ import annotations

import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .errors import GatewayError
from .gateway import Gateway

log = logging.getLogger("llm_gateway.server")


def make_handler(gateway: Gateway) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "llm-gateway/0.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            log.info("%s - %s", self.address_string(), format % args)

        def _send_json(self, status: int, body: dict, extra_headers: dict | None = None) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for name, value in (extra_headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def _send_error(self, exc: GatewayError) -> None:
            headers = {}
            if exc.retry_after is not None:
                headers["Retry-After"] = str(max(1, int(exc.retry_after + 0.999)))
            self._send_json(exc.status, exc.to_body(), headers)

        def do_GET(self) -> None:
            try:
                if self.path == "/health":
                    self._send_json(200, gateway.health())
                elif self.path == "/v1/usage":
                    self._send_json(200, gateway.usage(self.headers.get("Authorization")))
                else:
                    raise GatewayError(404, "not_found", f"No route for GET {self.path}")
            except GatewayError as exc:
                self._send_error(exc)

        def do_POST(self) -> None:
            try:
                if self.path != "/v1/chat/completions":
                    raise GatewayError(404, "not_found", f"No route for POST {self.path}")
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    payload = json.loads(raw.decode("utf-8")) if raw else None
                except (ValueError, UnicodeDecodeError) as exc:
                    raise GatewayError(400, "invalid_json",
                                       f"Request body is not valid JSON: {exc}") from exc
                result = gateway.handle_chat(self.headers.get("Authorization"), payload)
                headers = {
                    "X-Gateway-Provider": result["x_gateway"]["provider"],
                    "X-Gateway-Cost-Usd": str(result["x_gateway"]["cost_usd"]),
                }
                self._send_json(200, result, headers)
            except GatewayError as exc:
                self._send_error(exc)
            except BrokenPipeError:
                pass
            except Exception:  # pragma: no cover - defensive
                log.exception("unhandled error")
                self._send_json(500, {"error": {"code": "internal_error",
                                                "message": "Internal gateway error.",
                                                "type": "gateway_error"}})

    return Handler


def make_server(gateway: Gateway, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(gateway))


def serve(gateway: Gateway, host: str, port: int) -> None:
    server = make_server(gateway, host, port)
    log.info("llm-gateway listening on http://%s:%d", host, server.server_address[1])
    print(f"llm-gateway listening on http://{host}:{server.server_address[1]}")
    print("Try:  curl -s localhost:%d/health" % server.server_address[1])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        server.server_close()
